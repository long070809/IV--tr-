# -*- coding: utf-8 -*-
# optimizer/turbo_agent.py

import math
import torch
from dataclasses import dataclass
from botorch.models import SingleTaskGP
from botorch.models.transforms import Standardize, Warp
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch import fit_gpytorch_mll
from botorch.acquisition import qUpperConfidenceBound, qLogExpectedImprovement
from botorch.optim import optimize_acqf

from config.turbo_settings import DEVICE, DTYPE


@dataclass
class TurboState:
    dim: int
    batch_size: int
    role: str = "LogEI"      # "Greedy", "UCB", "LogEI", "Thompson"
    length: float = 0.8
    length_min: float = 0.05
    length_max: float = 1.6
    failure_counter: int = 0
    success_counter: int = 0
    failure_tolerance: int = 4
    success_tolerance: int = 2
    best_value: float = -float("inf")


class HeterogeneousTurboAgent:
    """
    ✅ 4 个 Trust Region + 同一个 GP 共享记忆（避免重复采样）
    ✅ warmup 结束后，一定使用 GP + (Greedy/UCB/LogEI/Thompson) portfolio
    ✅ 提供 total_batch，兼容你的 main 预算计算
    """

    def __init__(self, bounds, active_param_names, n_trust_regions=4, batch_size=1, seed=0):
        torch.manual_seed(seed)

        self.bounds = bounds.to(device=DEVICE, dtype=DTYPE)   # (2, D) in [0,1]
        self.dim = int(bounds.shape[1])
        self.param_names = list(active_param_names)
        self.n_trust_regions = int(n_trust_regions)
        self.batch_size = int(batch_size)

        # ✅ 关键：必须有 train_X / train_Y（你报错就是这里缺了）
        self.train_X = torch.empty((0, self.dim), dtype=DTYPE, device=DEVICE)
        self.train_Y = torch.empty((0, 1), dtype=DTYPE, device=DEVICE)

        # GP model
        self.model = None

        # warmup 阈值：至少 max(4, 2*dim) 个点后再拟合 GP 更稳
        self.warmup_n = max(4, 2 * self.dim)

        # 4 个异构 TR
        roles = ["Greedy", "UCB", "LogEI", "Thompson"]
        self.trust_regions = []
        for i in range(self.n_trust_regions):
            role = roles[i % len(roles)]
            tr = TurboState(dim=self.dim, batch_size=self.batch_size, role=role)
            # 角色初始半径微调
            if role == "Greedy":
                tr.length = 0.25
            elif role == "UCB":
                tr.length = 1.00
            else:
                tr.length = 0.80
            self.trust_regions.append(tr)

        # 供 main 计算预算用
        self.total_batch = self.n_trust_regions * self.batch_size

    # =========================================================
    # Public API
    # =========================================================
    def tell(self, x_new, y_new):
        """
        x_new: (N, D) in [0,1]
        y_new: (N, 1) objective to MAXIMIZE (你在 main 里喂的是 -loss)
        """
        if not torch.is_tensor(x_new):
            x_new = torch.tensor(x_new, dtype=DTYPE, device=DEVICE)
        if not torch.is_tensor(y_new):
            y_new = torch.tensor(y_new, dtype=DTYPE, device=DEVICE)

        x_new = x_new.to(device=DEVICE, dtype=DTYPE)
        y_new = y_new.to(device=DEVICE, dtype=DTYPE).view(-1, 1)

        self.train_X = torch.cat([self.train_X, x_new], dim=0)
        self.train_Y = torch.cat([self.train_Y, y_new], dim=0)

        # 更新 TR 状态（expand/shrink）
        self._update_trust_regions(y_new)

        # warmup 够了再拟合 GP
        if self.train_X.shape[0] >= self.warmup_n:
            self._fit_gp_model()

    def ask(self, x_center=None):
        """
        返回 (n_trust_regions*batch_size, D) 的候选点（归一化空间）
        x_center: (1, D) 用于 warm start / 强制以当前最优为中心
        """
        # 1) warmup：数据太少，先在中心附近抖动
        if self.train_X.shape[0] < self.warmup_n:
            return self._warm_start(x_center)

        # 2) 确保 GP 已训练
        if self.model is None:
            self._fit_gp_model()

        # 3) 全局最优作为共享中心（TR 共享记忆的关键）
        best_idx = int(torch.argmax(self.train_Y).item())
        global_center = self.train_X[best_idx].detach()

        # 4) 每个 TR 按角色生成一批点
        cands = []
        for tr in self.trust_regions:
            cand_tr = self._propose_for_tr(tr, global_center)
            cands.append(cand_tr)

        cand = torch.cat(cands, dim=0)

        # 5) 去重：避免 TR 之间 / batch 内重复采样
        cand = self._deduplicate(cand)

        return cand

    # =========================================================
    # GP
    # =========================================================
    def _fit_gp_model(self):
        # 标准化输出
        outcome_tf = Standardize(m=1)

        # 输入扭曲（可选但推荐：更适合非平稳）
        input_tf = Warp(indices=list(range(self.dim)))

        self.model = SingleTaskGP(
            train_X=self.train_X,
            train_Y=self.train_Y,
            input_transform=input_tf,
            outcome_transform=outcome_tf
        ).to(device=DEVICE, dtype=DTYPE)

        mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        fit_gpytorch_mll(mll)

    # =========================================================
    # Candidate generation
    # =========================================================
    def _propose_for_tr(self, tr: TurboState, center: torch.Tensor):
        """
        用 TR 的长度 + GP lengthscale 做各向异性边界，再按角色选 acquisition。
        """
        D = self.dim

        # lengthscale -> weights（短 lengthscale 更敏感，探索范围更小）
        ls = None
        try:
            ls = self.model.covar_module.base_kernel.lengthscale.detach().view(-1)
        except Exception:
            ls = torch.ones(D, dtype=DTYPE, device=DEVICE)

        # 变成 “敏感度” 权重：w ~ 1/ls
        w = 1.0 / (ls + 1e-6)
        w = w / (w.mean() + 1e-12)
        w = w / math.sqrt(D)

        # TR box
        half = (tr.length / 2.0)
        tr_lb = torch.clamp(center - half / w, 0.0, 1.0)
        tr_ub = torch.clamp(center + half / w, 0.0, 1.0)

        # acquisition by role
        if tr.role == "Greedy":
            acq = qUpperConfidenceBound(self.model, beta=0.05)
        elif tr.role == "UCB":
            acq = qUpperConfidenceBound(self.model, beta=4.0)
        elif tr.role == "Thompson":
            # 用随机 beta 的 UCB 近似 TS（更稳，不容易数值炸）
            beta = float(torch.empty(1).uniform_(6.0, 12.0).item())
            acq = qUpperConfidenceBound(self.model, beta=beta)
        else:  # LogEI
            acq = qLogExpectedImprovement(self.model, best_f=self.train_Y.max())

        # optimize acq
        # 注意：raw_samples/restarts 不要太大，否则你 HSpice 会被拖死
        cand, _ = optimize_acqf(
            acq_function=acq,
            bounds=torch.stack([tr_lb, tr_ub]),
            q=tr.batch_size,
            num_restarts=10, #建议2
            raw_samples=512,#建议调到32.因为gpu和cpu不同
            options={"maxiter": 100}, #建议跳到20
        )
        return cand

    def _warm_start(self, x_center=None):
        """
        warmup：输出 total_batch 个点
        - 1 个中心
        - 其余围绕中心抖动
        """
        if x_center is None:
            center = torch.full((1, self.dim), 0.5, dtype=DTYPE, device=DEVICE)
        else:
            if not torch.is_tensor(x_center):
                x_center = torch.tensor(x_center, dtype=DTYPE, device=DEVICE)
            center = x_center.view(1, -1).to(device=DEVICE, dtype=DTYPE)

        N = self.total_batch
        if N <= 1:
            return center

        noise = (torch.rand((N - 1, self.dim), dtype=DTYPE, device=DEVICE) - 0.5) * 0.20
        neigh = torch.clamp(center + noise, 0.0, 1.0)
        return torch.cat([center, neigh], dim=0)

    def _deduplicate(self, X):
        """
        避免重复点：如果与历史点或 batch 内点太近，做轻微 jitter
        """
        if X.shape[0] <= 1:
            return X

        eps = 1e-3
        hist = self.train_X.detach() if self.train_X.shape[0] > 0 else None

        out = []
        for i in range(X.shape[0]):
            x = X[i].clone()

            def _too_close(z, Y):
                d = torch.norm(Y - z.view(1, -1), dim=1)
                return bool((d < eps).any().item())

            # 最多 jitter 10 次
            for _ in range(10):
                bad = False
                if hist is not None and _too_close(x, hist):
                    bad = True
                if len(out) > 0:
                    Yb = torch.stack(out, dim=0)
                    if _too_close(x, Yb):
                        bad = True
                if not bad:
                    break
                jitter = (torch.rand_like(x) - 0.5) * 0.02
                x = torch.clamp(x + jitter, 0.0, 1.0)

            out.append(x)

        return torch.stack(out, dim=0)

    # =========================================================
    # Trust region update
    # =========================================================
    def _update_trust_regions(self, y_batch):
        """
        同步更新：这批里只要出现更好值，就算“成功”
        """
        batch_best = float(y_batch.max().item())

        for tr in self.trust_regions:
            if batch_best > tr.best_value + 1e-6:
                tr.success_counter += 1
                tr.failure_counter = 0
                tr.best_value = batch_best
            else:
                tr.success_counter = 0
                tr.failure_counter += 1

            # expand/shrink
            if tr.success_counter >= tr.success_tolerance:
                tr.length = min(tr.length * 2.0, tr.length_max)
                tr.success_counter = 0
            elif tr.failure_counter >= tr.failure_tolerance:
                tr.length = max(tr.length / 2.0, tr.length_min)
                tr.failure_counter = 0

            tr.length = float(max(tr.length, tr.length_min))
