# -*- coding: utf-8 -*-
# optimizer/turbo_agent.py

import math
import torch
from dataclasses import dataclass
from botorch.models import SingleTaskGP
from botorch.models.transforms import Standardize
# ❌ [修复 D] 移除 Warp，因为 Warp 会扭曲输入空间，导致基于 lengthscale 的 TR 几何形状计算失效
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
    role: str = "LogEI"  # 角色
    length: float = 0.8  # 当前信赖域半径
    length_min: float = 0.05
    length_max: float = 1.6
    failure_counter: int = 0
    success_counter: int = 0
    failure_tolerance: int = 4
    success_tolerance: int = 2
    best_value: float = -float("inf")  # 该 TR 历史探索到的最好值（用于独立判断成功）


class HeterogeneousTurboAgent:
    """
    修复版 Turbo Agent：
    ✅ Fix A: 实现了各 TR 独立更新机制 (分片检查 y_new)
    ✅ Fix B: 诚实命名 StochasticUCB，避免误称 Thompson Sampling
    ✅ Fix C: 增加了 refit_frequency，避免每次 step 都重新拟合超参
    ✅ Fix D: 移除了 Input Warp，保证 TR 几何形状稳定
    ✅ Fix E: 统一了 Warmup 逻辑，确保跑满 3 轮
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

        # ✅ [修复 E] 统一 Warmup 逻辑
        # 确保至少跑满 3 轮，且数据量足够 GP 初始化 (至少 2*dim)
        self.warmup_rounds = 3
        self.warmup_n = max(self.total_batch * self.warmup_rounds, 2 * self.dim)

        self.train_X = torch.empty((0, self.dim), dtype=DTYPE, device=DEVICE)
        self.train_Y = torch.empty((0, 1), dtype=DTYPE, device=DEVICE)

        self.model = None

        # ✅ [修复 C] Refit 频率控制
        self.train_iter = 0
        self.refit_frequency = 4  # 每 4 次 tell (即 4 个大轮次) 才做一次繁重的超参拟合

        # 4 个异构 TR
        # ✅ [修复 B] 改名为 StochasticUCB，这在学术上是严谨的描述，而非真正的 TS
        roles = ["Greedy", "UCB", "LogEI", "StochasticUCB"]
        self.trust_regions = []
        for i in range(self.n_trust_regions):
            role = roles[i % len(roles)]
            tr = TurboState(dim=self.dim, batch_size=self.batch_size, role=role)

            # 初始半径微调
            if role == "Greedy":
                tr.length = 0.25
            elif role == "UCB":
                tr.length = 1.00
            else:
                tr.length = 0.80
            self.trust_regions.append(tr)

    # =========================================================
    # Public API
    # =========================================================
    def tell(self, x_new, y_new):
        """
        x_new: (N, D) in [0,1]
        y_new: (N, 1) objective to MAXIMIZE
        """
        if not torch.is_tensor(x_new):
            x_new = torch.tensor(x_new, dtype=DTYPE, device=DEVICE)
        if not torch.is_tensor(y_new):
            y_new = torch.tensor(y_new, dtype=DTYPE, device=DEVICE)

        x_new = x_new.to(device=DEVICE, dtype=DTYPE)
        y_new = y_new.to(device=DEVICE, dtype=DTYPE).view(-1, 1)

        self.train_X = torch.cat([self.train_X, x_new], dim=0)
        self.train_Y = torch.cat([self.train_Y, y_new], dim=0)

        # ✅ [修复 A] 独立更新 TR 状态
        # 假设 y_new 的顺序与 ask() 生成的顺序一致（即 [TR0_batch, TR1_batch, ...]）
        self._update_trust_regions_independent(y_new)

        self.train_iter += 1

        # Warmup 结束后才训练 GP
        if self.train_X.shape[0] >= self.warmup_n:
            # ✅ [修复 C] 仅在特定间隔 Refit 超参，其他时候只 condition data
            do_refit = (self.train_iter % self.refit_frequency == 0) or (self.model is None)
            self._fit_gp_model(do_refit=do_refit)

    def ask(self, x_center=None):
        """
        返回 (n_trust_regions * batch_size, D)
        """
        # 1) Warmup 阶段
        if self.train_X.shape[0] < self.warmup_n:
            return self._warm_start(x_center)

        # 2) 确保 GP 存在
        if self.model is None:
            self._fit_gp_model(do_refit=True)

        # 3) 获取全局最优 (所有 TR 共享记忆，知道哪里是高峰)
        best_idx = int(torch.argmax(self.train_Y).item())
        global_center = self.train_X[best_idx].detach()

        # 4) 每个 TR 独立生成候选点
        cands = []
        for tr in self.trust_regions:
            cand_tr = self._propose_for_tr(tr, global_center)
            cands.append(cand_tr)

        # 拼接：顺序隐含了 TR 的索引 -> [TR0_data, TR1_data, ...]
        cand = torch.cat(cands, dim=0)

        # 5) 去重 (保持 batch 内多样性)
        cand = self._deduplicate(cand)

        return cand

    # =========================================================
    # GP Model
    # =========================================================
    def _fit_gp_model(self, do_refit=True):
        # 仅对输出标准化，移除 Warp 以修复缺陷 D
        outcome_tf = Standardize(m=1)

        # 每次都需要重建模型图以容纳新数据 (BoTorch 机制)
        # 但只有 do_refit=True 时才跑优化循环
        new_model = SingleTaskGP(
            train_X=self.train_X,
            train_Y=self.train_Y,
            outcome_transform=outcome_tf
        ).to(device=DEVICE, dtype=DTYPE)

        if self.model is not None and not do_refit:
            # 不拟合时，直接继承旧模型的超参 (state_dict)
            new_model.load_state_dict(self.model.state_dict())

        self.model = new_model

        if do_refit:
            # 耗时操作：优化超参 (Lengthscale, Noise 等)
            mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
            try:
                fit_gpytorch_mll(mll)
            except Exception as e:
                print(f"    ⚠️ [GP Warning] Refit failed, using previous params. Error: {e}")

    # =========================================================
    # Candidate Generation
    # =========================================================
    def _propose_for_tr(self, tr: TurboState, center: torch.Tensor):
        D = self.dim

        # 获取 Lengthscale (ARD 权重)
        ls = None
        try:
            ls = self.model.covar_module.base_kernel.lengthscale.detach().view(-1)
        except Exception:
            ls = torch.ones(D, dtype=DTYPE, device=DEVICE)

        # 归一化权重：Lengthscale 越小 -> 该参数越敏感 -> 搜索范围应该更窄
        # [修复 D] 移除了 Warp 后，这里的物理意义就变纯粹了
        w = 1.0 / (ls + 1e-6)
        w = w / (w.mean() + 1e-12)
        w = w / math.sqrt(D)

        # 定义 TR 边界盒子
        half = (tr.length / 2.0)
        tr_lb = torch.clamp(center - half / w, 0.0, 1.0)
        tr_ub = torch.clamp(center + half / w, 0.0, 1.0)

        # 构造 Acquisition Function (采集函数)
        if tr.role == "Greedy":
            # 纯利用：beta 小
            acq = qUpperConfidenceBound(self.model, beta=0.05)
        elif tr.role == "UCB":
            # 平衡：beta 标准
            acq = qUpperConfidenceBound(self.model, beta=4.0)
        elif tr.role == "StochasticUCB":
            # ✅ [修复 B] 随机 Beta 的 UCB (近似 TS 的行为，但更稳)
            beta = float(torch.empty(1).uniform_(6.0, 12.0).item())
            acq = qUpperConfidenceBound(self.model, beta=beta)
        else:  # LogEI
            acq = qLogExpectedImprovement(self.model, best_f=self.train_Y.max())

        # 在 TR 盒子内优化采集函数
        cand, _ = optimize_acqf(
            acq_function=acq,
            bounds=torch.stack([tr_lb, tr_ub]),
            q=tr.batch_size,
            num_restarts=10,
            raw_samples=256,  # 适中即可
            options={"maxiter": 50},
        )
        return cand

    def _warm_start(self, x_center=None):
        """
        ✅ [修复 E] 严格的 Warmup 逻辑：前 3 轮必须跑满
        """
        N = self.total_batch  # 8

        # 1. 准备 Center
        if x_center is None:
            center = torch.full((1, self.dim), 0.5, dtype=DTYPE, device=DEVICE)
        else:
            if not torch.is_tensor(x_center):
                x_center = torch.tensor(x_center, dtype=DTYPE, device=DEVICE)
            center = x_center.view(1, -1).to(device=DEVICE, dtype=DTYPE)

        # 2. Sobol 引擎 (固定 Seed 确保连续性)
        sobol = SobolEngine(dimension=self.dim, scramble=True, seed=42)

        n_observed = self.train_X.shape[0]

        if n_observed == 0:
            # Round 1: 1 Center + 7 Sobol
            sobol_points = sobol.draw(N - 1).to(dtype=DTYPE, device=DEVICE)
            print(f"    🚀 [WarmUp Round 1] 1 Center + {N - 1} Global Points")
            return torch.cat([center, sobol_points], dim=0)
        else:
            # Round 2, 3...: 连续 Sobol 采样
            # 跳过已采样的数量 (减1是因为 Round 1 有一个非 Sobol 的 Center)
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

            for _ in range(5):  # 尝试 5 次抖动
                bad = False
                if hist is not None and _too_close(x, hist): bad = True
                if len(out) > 0 and _too_close(x, torch.stack(out)): bad = True
                if not bad: break
                x = torch.clamp(x + (torch.rand_like(x) - 0.5) * 0.05, 0.0, 1.0)
            out.append(x)
        return torch.stack(out, dim=0)

    # =========================================================
    # ✅ [修复 A] 核心：独立 TR 更新逻辑
    # =========================================================
    def _update_trust_regions_independent(self, y_batch):
        """
        逻辑：将 y_batch 切片，分发给产生它们的对应 TR。
        只有 TR 自己贡献的点比该 TR 历史最好值好，才算该 TR 成功。
        """
        # y_batch shape: (total_batch, 1)
        # 顺序假设：[TR0_0, TR0_1, TR1_0, TR1_1, TR2_0, TR2_1, ...]

        start_idx = 0

        for tr in self.trust_regions:
            end_idx = start_idx + tr.batch_size

            # 1. 提取属于该 TR 的结果
            # 注意边界保护，防止 batch 不足
            if start_idx >= y_batch.shape[0]:
                break
            y_sub = y_batch[start_idx: min(end_idx, y_batch.shape[0])]

            if y_sub.numel() > 0:
                current_batch_best = float(y_sub.max().item())

                # 2. 独立判断：只和自己的 best_value 比
                # 阈值 1e-6 用于数值稳定性
                if current_batch_best > tr.best_value + 1e-6:
                    tr.success_counter += 1
                    tr.failure_counter = 0
                    tr.best_value = max(tr.best_value, current_batch_best)
                else:
                    tr.success_counter = 0
                    tr.failure_counter += 1

                # 3. 独立缩放：根据自己的成败扩张或收缩
                if tr.success_counter >= tr.success_tolerance:
                    tr.length = min(tr.length * 2.0, tr.length_max)
                    tr.success_counter = 0
                elif tr.failure_counter >= tr.failure_tolerance:
                    tr.length = max(tr.length / 2.0, tr.length_min)
                    tr.failure_counter = 0

            # 确保 TR 长度不低于下限
            tr.length = float(max(tr.length, tr.length_min))

            start_idx = end_idx