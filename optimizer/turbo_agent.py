# -*- coding: utf-8 -*-
# optimizer/turbo_agent.py

import math
import torch
from dataclasses import dataclass
from botorch.models import SingleTaskGP
from botorch.models.transforms import Standardize
# ❌ [修复 D] 移除 Warp
# from botorch.models.transforms import Warp
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch import fit_gpytorch_mll
from botorch.acquisition import qUpperConfidenceBound, qLogExpectedImprovement
from botorch.optim import optimize_acqf
from torch.quasirandom import SobolEngine

from config.turbo_settings import DEVICE, DTYPE


@dataclass
class TurboState:
    dim: int
    batch_size: int
    role: str = "LogEI"  # 统一角色
    length: float = 0.8  # 当前信赖域半径
    length_min: float = 0.05
    length_max: float = 1.6
    failure_counter: int = 0
    success_counter: int = 0
    failure_tolerance: int = 4
    success_tolerance: int = 2
    best_value: float = -float("inf")


class HeterogeneousTurboAgent:
    """
    修改版 Turbo Agent：
    ✅ 全员 LogEI 并行加速
    ✅ 梯队半径初始化 (1.6 -> 0.2)，实现多尺度搜索
    """

    def __init__(self, bounds, active_param_names, n_trust_regions=4, batch_size=2, seed=0):
        torch.manual_seed(seed)

        self.bounds = bounds.to(device=DEVICE, dtype=DTYPE)
        self.dim = int(bounds.shape[1])
        self.param_names = list(active_param_names)
        self.n_trust_regions = int(n_trust_regions)
        self.batch_size = int(batch_size)

        # 预算计算
        self.total_batch = self.n_trust_regions * self.batch_size

        # Warmup 逻辑
        self.warmup_rounds = 3
        self.warmup_n = max(self.total_batch * self.warmup_rounds, 2 * self.dim)

        self.train_X = torch.empty((0, self.dim), dtype=DTYPE, device=DEVICE)
        self.train_Y = torch.empty((0, 1), dtype=DTYPE, device=DEVICE)

        self.model = None

        # Refit 频率控制
        self.train_iter = 0
        self.refit_frequency = 4

        # =========================================================
        # 🚀 [核心修改 1] 统一使用 LogEI，但采用"梯队半径"策略
        # =========================================================
        self.trust_regions = []

        # 定义梯队半径：从极度激进(1.6)到极度保守(0.2)
        # 这样即使都用 LogEI，它们搜索的范围和"视野"也是完全不同的，天然形成了并行互补
        # TR0(1.6): 负责全局探索 (Exploration)
        # TR1(0.8): 标准 TuRBO 行为
        # TR2(0.5): 局部收敛
        # TR3(0.2): 负责极高精度微调 (Exploitation)
        initial_lengths = [1.6, 0.8, 0.5, 0.2]

        for i in range(self.n_trust_regions):
            tr = TurboState(dim=self.dim, batch_size=self.batch_size, role="LogEI")

            # 循环分配梯队半径
            tr.length = initial_lengths[i % len(initial_lengths)]

            # 可选：半径大的 TR 可以给更高的容忍度，让它多跑几轮
            if tr.length > 1.0:
                tr.failure_tolerance = 8  # 更有耐心

            self.trust_regions.append(tr)

    # =========================================================
    # Public API (tell, ask) 保持不变
    # =========================================================
    def tell(self, x_new, y_new):
        if not torch.is_tensor(x_new):
            x_new = torch.tensor(x_new, dtype=DTYPE, device=DEVICE)
        if not torch.is_tensor(y_new):
            y_new = torch.tensor(y_new, dtype=DTYPE, device=DEVICE)

        x_new = x_new.to(device=DEVICE, dtype=DTYPE)
        y_new = y_new.to(device=DEVICE, dtype=DTYPE).view(-1, 1)

        self.train_X = torch.cat([self.train_X, x_new], dim=0)
        self.train_Y = torch.cat([self.train_Y, y_new], dim=0)

        self._update_trust_regions_independent(y_new)

        self.train_iter += 1

        if self.train_X.shape[0] >= self.warmup_n:
            do_refit = (self.train_iter % self.refit_frequency == 0) or (self.model is None)
            self._fit_gp_model(do_refit=do_refit)

    def ask(self, x_center=None):
        if self.train_X.shape[0] < self.warmup_n:
            return self._warm_start(x_center)

        if self.model is None:
            self._fit_gp_model(do_refit=True)

        # 3) 全局最优作为共享中心
        best_idx = int(torch.argmax(self.train_Y).item())
        global_center = self.train_X[best_idx].detach()

        cands = []
        for tr in self.trust_regions:
            cand_tr = self._propose_for_tr(tr, global_center)
            cands.append(cand_tr)

        cand = torch.cat(cands, dim=0)
        cand = self._deduplicate(cand)

        return cand

    # =========================================================
    # GP Model (保持之前的多启动拟合逻辑)
    # =========================================================
    def _fit_gp_model(self, do_refit=True):
        import warnings
        from gpytorch.utils.warnings import GPInputWarning
        from botorch.exceptions import InputDataWarning

        outcome_tf = Standardize(m=1)

        def _create_and_fit(state_dict=None):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", GPInputWarning)
                warnings.simplefilter("ignore", InputDataWarning)

                model = SingleTaskGP(
                    train_X=self.train_X,
                    train_Y=self.train_Y,
                    outcome_transform=outcome_tf
                ).to(device=DEVICE, dtype=DTYPE)

                if state_dict is not None:
                    model.load_state_dict(state_dict)

                mll = ExactMarginalLogLikelihood(model.likelihood, model)

                try:
                    fit_gpytorch_mll(mll, max_attempts=1)
                    model.eval()
                    output = model(self.train_X)
                    loss = -mll(output, self.train_Y.view(-1))
                    return model, float(loss.item())
                except Exception:
                    return model, -float("inf")

        if self.model is None or do_refit:
            candidates = []
            if self.model is not None:
                candidates.append(_create_and_fit(self.model.state_dict()))
            N_RESTARTS = 3
            for _ in range(N_RESTARTS):
                candidates.append(_create_and_fit(state_dict=None))
            best_model, best_mll = max(candidates, key=lambda x: x[1])
            self.model = best_model
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", InputDataWarning)
                old_state = self.model.state_dict()
                self.model = SingleTaskGP(
                    train_X=self.train_X,
                    train_Y=self.train_Y,
                    outcome_transform=outcome_tf
                ).to(device=DEVICE, dtype=DTYPE)
                self.model.load_state_dict(old_state)

    # =========================================================
    # Candidate Generation
    # =========================================================
    def _propose_for_tr(self, tr: TurboState, center: torch.Tensor):
        D = self.dim

        # 获取 Lengthscale
        ls = None
        try:
            ls = self.model.covar_module.base_kernel.lengthscale.detach().view(-1)
        except Exception:
            ls = torch.ones(D, dtype=DTYPE, device=DEVICE)

        w = 1.0 / (ls + 1e-6)
        w = w / (w.mean() + 1e-12)
        w = w / math.sqrt(D)

        # 定义 TR 边界盒子
        half = (tr.length / 2.0)
        tr_lb = torch.clamp(center - half / w, 0.0, 1.0)
        tr_ub = torch.clamp(center + half / w, 0.0, 1.0)

        # =========================================================
        # 🚀 [核心修改 2] 纯粹的 qLogEI 逻辑
        # =========================================================

        # 1. 确定 best_f (对于 LogEI 极其重要)
        # 过滤掉可能的极差值/报错值，确保 best_f 是有效的
        if self.train_Y.shape[0] > 0:
            best_f = self.train_Y.max()
        else:
            best_f = torch.tensor(0.0, device=DEVICE, dtype=DTYPE)

        # 2. 构建 qLogEI
        # 为什么并行有效？
        # 因为我们用了 q=tr.batch_size (这里是2)，BoTorch 会生成 2 个互不相同的点
        # 即使 4 个 TR 都用 LogEI，因为它们的 tr_lb/tr_ub (盒子大小) 不同，
        # 它们看到的"世界"不同，生成的点自然也不会重复。
        acq = qLogExpectedImprovement(
            model=self.model,
            best_f=best_f,
            # sampler, objective 等参数使用默认即可，BoTorch会自动处理 q-batch
        )

        # 3. 优化采集函数
        cand, _ = optimize_acqf(
            acq_function=acq,
            bounds=torch.stack([tr_lb, tr_ub]),
            q=tr.batch_size,
            num_restarts=10,
            raw_samples=512,  # 保持适中
            options={"maxiter": 50},
        )
        return cand

    def _warm_start(self, x_center=None):
        N = self.total_batch
        if x_center is None:
            center = torch.full((1, self.dim), 0.5, dtype=DTYPE, device=DEVICE)
        else:
            if not torch.is_tensor(x_center):
                x_center = torch.tensor(x_center, dtype=DTYPE, device=DEVICE)
            center = x_center.view(1, -1).to(device=DEVICE, dtype=DTYPE)

        sobol = SobolEngine(dimension=self.dim, scramble=True, seed=42)
        n_observed = self.train_X.shape[0]

        if n_observed == 0:
            sobol_points = sobol.draw(N - 1).to(dtype=DTYPE, device=DEVICE)
            print(f"    🚀 [WarmUp Round 1] 1 Center + {N - 1} Global Points")
            return torch.cat([center, sobol_points], dim=0)
        else:
            skip_count = max(0, n_observed - 1)
            sobol.fast_forward(skip_count)
            sobol_points = sobol.draw(N).to(dtype=DTYPE, device=DEVICE)
            current_round = (n_observed // N) + 1
            print(f"    🚀 [WarmUp Round {current_round}] {N} New Global Points")
            return sobol_points

    def _deduplicate(self, X):
        if X.shape[0] <= 1: return X
        eps = 1e-3
        hist = self.train_X.detach() if self.train_X.shape[0] > 0 else None
        out = []
        for i in range(X.shape[0]):
            x = X[i].clone()

            def _too_close(z, Y):
                return bool((torch.norm(Y - z.view(1, -1), dim=1) < eps).any().item())

            for _ in range(5):
                bad = False
                if hist is not None and _too_close(x, hist): bad = True
                if len(out) > 0 and _too_close(x, torch.stack(out)): bad = True
                if not bad: break
                x = torch.clamp(x + (torch.rand_like(x) - 0.5) * 0.05, 0.0, 1.0)
            out.append(x)
        return torch.stack(out, dim=0)

    def _update_trust_regions_independent(self, y_batch):
        start_idx = 0
        for tr in self.trust_regions:
            end_idx = start_idx + tr.batch_size
            if start_idx >= y_batch.shape[0]:
                break
            y_sub = y_batch[start_idx: min(end_idx, y_batch.shape[0])]

            if y_sub.numel() > 0:
                current_batch_best = float(y_sub.max().item())
                if current_batch_best > tr.best_value + 1e-6:
                    tr.success_counter += 1
                    tr.failure_counter = 0
                    tr.best_value = max(tr.best_value, current_batch_best)
                else:
                    tr.success_counter = 0
                    tr.failure_counter += 1

                if tr.success_counter >= tr.success_tolerance:
                    tr.length = min(tr.length * 2.0, tr.length_max)
                    tr.success_counter = 0
                elif tr.failure_counter >= tr.failure_tolerance:
                    tr.length = max(tr.length / 2.0, tr.length_min)
                    tr.failure_counter = 0

            tr.length = float(max(tr.length, tr.length_min))
            start_idx = end_idx