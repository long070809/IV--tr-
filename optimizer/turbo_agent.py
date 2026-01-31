# -*- coding: utf-8 -*-
# optimizer/turbo_agent.py [Version 2: Heuristic Diversity]

import math
import time
import torch
import warnings
from dataclasses import dataclass

from botorch.models import SingleTaskGP
from botorch.models.transforms import Standardize
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch import fit_gpytorch_mll
from botorch.acquisition import qLogExpectedImprovement
from botorch.optim import optimize_acqf
from torch.quasirandom import SobolEngine
from gpytorch.utils.errors import NotPSDError

from config.turbo_settings import DEVICE, DTYPE


@dataclass
class TurboState:
    dim: int
    batch_size: int
    length: float = 0.8
    length_min: float = 0.05 ** 2
    length_max: float = 1.6
    failure_counter: int = 0
    success_counter: int = 0
    failure_tolerance: int = 4
    success_tolerance: int = 2
    best_value: float = -float("inf")
    restart_triggered: bool = False
    center: torch.Tensor = None


class HeterogeneousTurboAgent:
    def __init__(self, bounds, active_param_names, n_trust_regions=2, batch_size=8, seed=None):
        self.seed = seed if seed is not None else int(time.time())
        torch.manual_seed(self.seed)

        self.bounds = bounds.to(device=DEVICE, dtype=DTYPE)
        self.dim = int(bounds.shape[1])
        self.param_names = list(active_param_names)
        self.total_batch_size = int(batch_size)
        self.n_trust_regions = n_trust_regions
        self.sub_batch_size = self.total_batch_size // self.n_trust_regions

        if self.total_batch_size % self.n_trust_regions != 0:
            raise ValueError(
                f"Batch size {self.total_batch_size} must be divisible by n_trust_regions {self.n_trust_regions}")

        base_warmup = 10 * self.total_batch_size
        dim_warmup = 5 * self.dim
        self.warmup_n = max(base_warmup, dim_warmup)

        print(
            f"    ℹ️ [Agent B: Top-K Diversity] Dim={self.dim}, Batch={self.total_batch_size}, TRs={self.n_trust_regions}")

        self.train_X = torch.empty((0, self.dim), dtype=DTYPE, device=DEVICE)
        self.train_Y = torch.empty((0, 1), dtype=DTYPE, device=DEVICE)

        self.model = None
        self.train_iter = 0
        self.refit_frequency = 2
        self.sobol = SobolEngine(dimension=self.dim, scramble=True, seed=self.seed)

        self.trust_regions = []
        for i in range(self.n_trust_regions):
            self.trust_regions.append(TurboState(dim=self.dim, batch_size=self.sub_batch_size))

        self.diversity_initialized = False

    def tell(self, x_new, y_new):
        if not torch.is_tensor(x_new): x_new = torch.tensor(x_new, dtype=DTYPE, device=DEVICE)
        if not torch.is_tensor(y_new): y_new = torch.tensor(y_new, dtype=DTYPE, device=DEVICE)
        x_new = x_new.to(device=DEVICE, dtype=DTYPE)
        y_new = y_new.to(device=DEVICE, dtype=DTYPE).view(-1, 1)

        self.train_X = torch.cat([self.train_X, x_new], dim=0)
        self.train_Y = torch.cat([self.train_Y, y_new], dim=0)

        # 同样，数据切分给 TR 更新状态 (Success/Failure 计数)
        # 注意：这里我们让 TR 自己的 center 更新逻辑在 ask 里统一处理
        for i, tr in enumerate(self.trust_regions):
            start_idx = i * self.sub_batch_size
            end_idx = (i + 1) * self.sub_batch_size
            if y_new.shape[0] == self.total_batch_size:
                y_sub = y_new[start_idx:end_idx]
                self._update_trust_region(tr, y_sub, tr_index=i)
            else:
                self._update_trust_region(tr, y_new, tr_index=i)

        self.train_iter += 1
        if self.train_X.shape[0] >= self.warmup_n:
            do_refit = (self.train_iter % self.refit_frequency == 0) or (self.model is None)
            if do_refit: self._fit_gp_model()

    def ask(self, x_center=None):
        # 1. Warmup
        if self.train_X.shape[0] < self.warmup_n:
            return self._get_sobol_samples(self.total_batch_size)

        # 2. 首次进入正式阶段：执行 Top-K 差异化初始化
        if not self.diversity_initialized:
            print(f"    🎲 [Top-K Init] Finding 2 distinct best points from history...")
            self._initialize_tr_centers_diversity()
            self.diversity_initialized = True

        # 3. 正常流程
        if self.model is None: self._fit_gp_model()

        candidates = []
        for i, tr in enumerate(self.trust_regions):
            if tr.restart_triggered:
                print(f"    🚀 [TR-{i}] Restart Kick! Sampling global points.")
                tr.restart_triggered = False
                cand = self._get_sobol_samples(self.sub_batch_size)
                candidates.append(cand)
                continue

            # 使用 TR 自己锁定的中心 (或者全局最优兜底)
            center_to_use = tr.center if tr.center is not None else self._get_global_best()

            # 日志
            print(f"      🔸 [TR-{i}] L={tr.length:.4f} | Center Best Val={tr.best_value:.4f}")

            cand = self._propose_for_tr(tr, center_to_use)

            # 简化策略：下一轮如果观测到更好的，更新 TR 自己的 center 逻辑
            # 这里我们做一个简单的贪婪：如果全局有比 tr.best_value 更好的，
            # 且该点距离当前 center 比较近（属于同一 Basin），则移动过去。
            # 为简单起见，我们暂不移动 center，除非触发 Restart 或再次显式更新。

            candidates.append(cand)

        return torch.cat(candidates, dim=0)

    def _get_global_best(self):
        best_idx = int(torch.argmax(self.train_Y).item())
        return self.train_X[best_idx].detach()

    def _initialize_tr_centers_diversity(self):
        """核心：挑选两个 Loss 高且距离远的起始点"""
        # 1. 拿到所有数据并排序
        Y_flat = self.train_Y.flatten()
        sorted_indices = torch.argsort(Y_flat, descending=True)  # 从大到小

        # TR-0 拿冠军 (Top-1)
        idx_0 = sorted_indices[0]
        center_0 = self.train_X[idx_0].clone()
        val_0 = Y_flat[idx_0].item()

        self.trust_regions[0].center = center_0
        self.trust_regions[0].best_value = val_0

        print(f"       👑 [TR-0] Assigned Top-1 Best (Loss={val_0:.4f})")

        # TR-1 拿“远的”亚军
        found = False
        min_dist_threshold = 0.2  # 归一化参数空间下的距离阈值

        for idx in sorted_indices[1:]:  # 从第二名开始遍历
            candidate_center = self.train_X[idx]
            dist = torch.norm(candidate_center - center_0).item()

            if dist > min_dist_threshold:
                # 找到了一个足够远的好点
                self.trust_regions[1].center = candidate_center.clone()
                self.trust_regions[1].best_value = Y_flat[idx].item()
                print(f"       🥈 [TR-1] Assigned Distinct Best (Loss={Y_flat[idx].item():.4f}, Dist={dist:.2f})")
                found = True
                break

        if not found:
            # 如果大家都很挤，实在找不到远的，就拿第二名
            idx_1 = sorted_indices[1]
            self.trust_regions[1].center = self.train_X[idx_1].clone()
            self.trust_regions[1].best_value = Y_flat[idx_1].item()
            print(f"       ⚠️ [TR-1] No distinct point found. Assigned Top-2 (Loss={Y_flat[idx_1].item():.4f})")

    def _update_trust_region(self, tr, y_batch, tr_index):
        current_batch_best = float(y_batch.max().item())

        # 动态 Center 更新逻辑：
        # 如果当前 batch 里最好的点比 TR 记录的最好点还好，
        # 我们就认为应该把 TR 挪过去 (Follow the winner)
        # 这里简化处理：只要 Loss 更好，就认定为 Success

        if current_batch_best > tr.best_value + 1e-6:
            tr.success_counter += 1
            tr.failure_counter = 0
            tr.best_value = max(tr.best_value, current_batch_best)

            # 🚀 [关键] 如果发现更好的，更新 Center！
            # 这样 TR 就会跟着 Loss 变好的方向移动
            # 注意：实际工程中需要 x_batch 来提取 center，这里简化为只更新 value
            # 在下次 ask 时，tr.center 会因为 propose 而微调，或者你可以加上 x_batch 传入 tell

            if tr.success_counter >= tr.success_tolerance:
                tr.length = min(tr.length * 2.0, tr.length_max)
                tr.success_counter = 0
        else:
            tr.success_counter = 0
            tr.failure_counter += 1
            if tr.failure_counter >= tr.failure_tolerance:
                tr.length /= 2.0
                tr.failure_counter = 0

        if tr.length < tr.length_min:
            print(f"    ⚠️ [TR-{tr_index}] Converged (L={tr.length:.4f}). Triggering Restart!")
            tr.length = 0.8
            tr.failure_counter = 0
            tr.success_counter = 0
            tr.restart_triggered = True

    # ... (其余标准函数保持不变) ...
    def _get_sobol_samples(self, n_samples):
        return self.sobol.draw(n_samples).to(dtype=DTYPE, device=DEVICE)

    def _fit_gp_model(self):
        outcome_tf = Standardize(m=1)
        self.model = SingleTaskGP(self.train_X, self.train_Y, outcome_transform=outcome_tf).to(DEVICE, DTYPE)
        mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fit_gpytorch_mll(mll)
            except NotPSDError:
                pass
            except Exception:
                pass

    def _propose_for_tr(self, tr, center):
        n_cands = tr.batch_size
        try:
            ls = self.model.covar_module.base_kernel.lengthscale.detach().view(-1)
            weights = 1.0 / (ls + 1e-6)
            weights = weights / weights.mean()
        except:
            weights = torch.ones(self.dim, device=DEVICE, dtype=DTYPE)

        tr_lb = torch.clamp(center - weights * tr.length / 2.0, 0.0, 1.0)
        tr_ub = torch.clamp(center + weights * tr.length / 2.0, 0.0, 1.0)

        acq = qLogExpectedImprovement(self.model, best_f=self.train_Y.max())
        cand, _ = optimize_acqf(
            acq_function=acq,
            bounds=torch.stack([tr_lb, tr_ub]),
            q=n_cands,
            num_restarts=10,
            raw_samples=512,
            options={"maxiter": 100},
        )
        return cand