# -*- coding: utf-8 -*-
import math
import torch
from dataclasses import dataclass, field
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from botorch.models.transforms import Standardize
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.priors import GammaPrior
from botorch.acquisition import qUpperConfidenceBound, qLogExpectedImprovement
from botorch.optim import optimize_acqf

# ✅ 用你工程里的统一配置（不要自己重新定义 DEVICE/DTYPE）
from config.turbo_settings import DEVICE, DTYPE


@dataclass
class TurboState:
    dim: int
    batch_size: int
    length: float = 0.8
    length_min: float = 0.05
    length_max: float = 1.6
    failure_counter: int = 0
    failure_tolerance: int = 4
    success_counter: int = 0
    success_tolerance: int = 2
    best_value: float = -float("inf")
    role: str = "LogEI"  # "Greedy", "UCB", "LogEI", "Thompson"

    # ✅ 每个 TR 自己的训练集（你要“独立”就必须这样）
    train_X: torch.Tensor = field(default_factory=lambda: torch.empty(0, 1))
    train_Y: torch.Tensor = field(default_factory=lambda: torch.empty(0, 1))
    model: object = None
    center: torch.Tensor = None  # (D,) in [0,1]


class HeterogeneousTurboAgent:
    """
    4 个异构 Trust Region，每个 TR 自己维护 train_X/train_Y/model（更接近“独立 TR”）。
    ask() 输出顺序固定：TR1 的 q 点 + TR2 的 q 点 + TR3 的 q 点 + TR4 的 q 点
    tell() 按这个顺序切片更新各 TR。
    """
    def __init__(self, bounds, active_param_names, n_trust_regions=4, batch_size=1):
        self.bounds = bounds.to(DEVICE).to(DTYPE)  # (2, D)
        self.dim = bounds.shape[1]
        self.param_names = active_param_names
        self.n_trust_regions = n_trust_regions
        self.batch_size = batch_size

        self.trust_regions = []
        roles = ["Greedy", "UCB", "LogEI", "Thompson"]

        for i in range(n_trust_regions):
            role = roles[i % len(roles)]
            tr = TurboState(dim=self.dim, batch_size=batch_size, role=role)

            if role == "Greedy":
                tr.length = 0.25
            elif role == "UCB":
                tr.length = 1.00
            elif role == "Thompson":
                tr.length = 0.60
            else:
                tr.length = 0.80

            tr.train_X = torch.empty((0, self.dim), dtype=DTYPE, device=DEVICE)
            tr.train_Y = torch.empty((0, 1), dtype=DTYPE, device=DEVICE)
            self.trust_regions.append(tr)

        # 记录 ask() 的切片，tell() 用来分发
        self._last_slices = None

    @property
    def total_batch(self):
        return self.n_trust_regions * self.batch_size

    def tell(self, x_new, y_new):
        """
        x_new: (total_batch, D), y_new: (total_batch, 1) 这里 y_new 必须是“要最大化”的值（例如 -Loss）
        """
        if not torch.is_tensor(x_new):
            x_new = torch.tensor(x_new, dtype=DTYPE, device=DEVICE)
        if not torch.is_tensor(y_new):
            y_new = torch.tensor(y_new, dtype=DTYPE, device=DEVICE)
        if y_new.ndim == 1:
            y_new = y_new.view(-1, 1)

        assert x_new.shape[0] == y_new.shape[0], "x_new/y_new batch 不一致"
        assert self._last_slices is not None, "tell() 前必须先 ask()"

        # ✅ 按 TR 分发更新
        for tr_idx, (st, ed) in enumerate(self._last_slices):
            tr = self.trust_regions[tr_idx]
            xs = x_new[st:ed]
            ys = y_new[st:ed]

            tr.train_X = torch.cat([tr.train_X, xs], dim=0)
            tr.train_Y = torch.cat([tr.train_Y, ys], dim=0)

            # 更新 best / center
            bmax = ys.max().item()
            if bmax > tr.best_value + 1e-3 * (abs(tr.best_value) + 1.0):
                tr.success_counter += 1
                tr.failure_counter = 0
                tr.best_value = bmax
                # 把本段最优点作为 TR center
                local_best_i = torch.argmax(ys).item()
                tr.center = xs[local_best_i].detach().clone()
            else:
                tr.success_counter = 0
                tr.failure_counter += 1

            # 调整半径
            if tr.success_counter >= tr.success_tolerance:
                tr.length = min(tr.length * 2.0, tr.length_max)
                tr.success_counter = 0
            elif tr.failure_counter >= tr.failure_tolerance:
                tr.length = max(tr.length / 2.0, tr.length_min)
                tr.failure_counter = 0

            # 训练该 TR 的 GP（点太少就不训）
            if tr.train_X.shape[0] >= max(6, 2 * self.dim):
                tr.model = self._fit_gp_model(tr.train_X, tr.train_Y)

    def _min_dist(self, x, X):
        # x: (1, d), X: (n, d)
        if X is None or X.numel() == 0:
            return float("inf")
        d = torch.cdist(x, X).min().item()
        return d

    def ask(self, x_center=None):
        # 1) 初期数据太少：warm start（但不要永远卡在这里）
        #    建议至少攒够 2*d 个点再 GP（经验值）
        if self.train_X.shape[0] < max(4, 2 * self.dim):
            return self._generate_warm_start(x_center)

        # 2) 确保 GP 已训练
        if self.model is None:
            self._fit_gp_model()

        # 3) 全局最优作为中心
        best_idx = self.train_Y.argmax()
        global_center = self.train_X[best_idx].detach()

        # 4) 跨 TR 通信：本轮 pending
        X_pending = torch.empty((0, self.dim), dtype=DTYPE, device=DEVICE)

        candidates = []
        for tr in self.trust_regions:
            cand = self._generate_candidate_for_tr(tr, global_center, X_pending)

            # 5) 额外去重：与历史点 + pending 过近就强制扰动/重采样
            min_dist_hist = self._min_dist(cand, self.train_X)
            min_dist_pend = self._min_dist(cand, X_pending)
            if min(min_dist_hist, min_dist_pend) < 0.01:
                # 直接随机一个（也可以循环重试 optimize）
                noise = (torch.rand_like(cand) - 0.5) * 0.2 * tr.length
                cand = torch.clamp(cand + noise, 0.0, 1.0)

            candidates.append(cand)
            X_pending = torch.cat([X_pending, cand], dim=0)

        return torch.cat(candidates, dim=0)

    # ------------------------ GP / Candidate ------------------------

    def _fit_gp_model(self, train_X, train_Y):
        """
        ✅ 用 outcome_transform=Standardize：这样 acquisition 的 best_f 用原尺度即可，不会错标尺
        """
        covar_module = ScaleKernel(
            MaternKernel(
                nu=2.5,
                ard_num_dims=self.dim,
                lengthscale_prior=GammaPrior(3.0, 6.0),
            )
        )
        model = SingleTaskGP(
            train_X=train_X,
            train_Y=train_Y,
            covar_module=covar_module,
            outcome_transform=Standardize(m=1),
        )
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll)
        return model

    def _generate_candidate_for_tr(self, tr, center, X_pending):
        weights = self.model.covar_module.base_kernel.lengthscale.squeeze().detach()
        weights = weights / weights.mean()
        weights = weights / math.sqrt(self.dim)

        tr_lb = torch.clamp(center - weights * tr.length / 2.0, 0.0, 1.0)
        tr_ub = torch.clamp(center + weights * tr.length / 2.0, 0.0, 1.0)

        if tr.role == "Greedy":
            acq = qUpperConfidenceBound(self.model, beta=0.01, X_pending=X_pending)
        elif tr.role == "UCB":
            acq = qUpperConfidenceBound(self.model, beta=4.0, X_pending=X_pending)
        elif tr.role == "Thompson":
            acq = qUpperConfidenceBound(self.model, beta=10.0, X_pending=X_pending)
        else:
            acq = qLogExpectedImprovement(self.model, best_f=self.train_Y.max(), X_pending=X_pending)

        cand, _ = optimize_acqf(
            acq_function=acq,
            bounds=torch.stack([tr_lb, tr_ub]),
            q=self.batch_size,
            num_restarts=8,
            raw_samples=128,
            options={"batch_limit": 4, "maxiter": 50},
        )
        return cand

    def _rand_in_tr(self, center, length, q=1):
        noise = (torch.rand((q, self.dim), dtype=DTYPE, device=DEVICE) - 0.5) * length
        x = torch.clamp(center.view(1, -1) + noise, 0.0, 1.0)
        return x

    def _generate_warm_start_for_tr(self, tr: TurboState, x_center):
        """
        ✅ 保证每个 TR 返回 q=batch_size 个点
        """
        if x_center is None:
            base = torch.ones((1, self.dim), dtype=DTYPE, device=DEVICE) * 0.5
        else:
            if not torch.is_tensor(x_center):
                x_center = torch.tensor(x_center, dtype=DTYPE, device=DEVICE)
            base = x_center.view(1, -1)

        # 初始化 center
        if tr.center is None:
            tr.center = base.view(-1).detach().clone()

        # 第一个点：center；其余点：小扰动
        q = self.batch_size
        if q == 1:
            return base

        noise = (torch.rand((q - 1, self.dim), dtype=DTYPE, device=DEVICE) - 0.5) * 0.1
        neigh = torch.clamp(base + noise, 0.0, 1.0)
        return torch.cat([base, neigh], dim=0)
