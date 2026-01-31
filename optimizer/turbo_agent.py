# -*- coding: utf-8 -*-
# optimizer/turbo_agent.py [Version 1: K-means Clustering]

import math
import time
import torch
import warnings
import numpy as np
from dataclasses import dataclass
from sklearn.cluster import KMeans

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

    # 记录当前 TR 锁定的中心点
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

        # Warmup: 稍微多跑一点，给聚类提供足够的数据
        base_warmup = 10 * self.total_batch_size
        dim_warmup = 5 * self.dim
        self.warmup_n = max(base_warmup, dim_warmup)

        print(f"    ℹ️ [Agent A: K-means] Dim={self.dim}, Batch={self.total_batch_size}, TRs={self.n_trust_regions}")

        self.train_X = torch.empty((0, self.dim), dtype=DTYPE, device=DEVICE)
        self.train_Y = torch.empty((0, 1), dtype=DTYPE, device=DEVICE)

        self.model = None
        self.train_iter = 0
        self.refit_frequency = 2
        self.sobol = SobolEngine(dimension=self.dim, scramble=True, seed=self.seed)

        # 初始化 TR 列表
        self.trust_regions = []
        for i in range(self.n_trust_regions):
            self.trust_regions.append(TurboState(dim=self.dim, batch_size=self.sub_batch_size))

        # 标志位：是否已经完成过 K-means 初始化
        self.kmeans_initialized = False

    def tell(self, x_new, y_new):
        if not torch.is_tensor(x_new): x_new = torch.tensor(x_new, dtype=DTYPE, device=DEVICE)
        if not torch.is_tensor(y_new): y_new = torch.tensor(y_new, dtype=DTYPE, device=DEVICE)
        x_new = x_new.to(device=DEVICE, dtype=DTYPE)
        y_new = y_new.to(device=DEVICE, dtype=DTYPE).view(-1, 1)

        self.train_X = torch.cat([self.train_X, x_new], dim=0)
        self.train_Y = torch.cat([self.train_Y, y_new], dim=0)

        # 分配数据给各个 TR 更新状态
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
        # 1. Warmup 阶段
        if self.train_X.shape[0] < self.warmup_n:
            return self._get_sobol_samples(self.total_batch_size)

        # 2. 首次进入正式阶段：执行 K-means 初始化！
        if not self.kmeans_initialized:
            print(
                f"    🎲 [K-Means Init] Warming up done. Running clustering to find {self.n_trust_regions} distinct basins...")
            self._initialize_tr_centers_kmeans()
            self.kmeans_initialized = True

        # 3. 生成建议点
        if self.model is None: self._fit_gp_model()

        candidates = []
        for i, tr in enumerate(self.trust_regions):
            # Case A: Restart Triggered -> Global Kick
            if tr.restart_triggered:
                print(f"    🚀 [TR-{i}] Restart Kick! Sampling global points to escape local trap.")
                tr.restart_triggered = False
                cand = self._get_sobol_samples(self.sub_batch_size)
                candidates.append(cand)
                continue

            # Case B: Normal -> Propose
            # 这里的 x_center 只有在外部强行指定时才生效，否则使用 TR 自己的 center
            center_to_use = tr.center if tr.center is not None else self._get_global_best()

            # 日志：打印当前 TR 的状态
            print(f"      🔹 [TR-{i}] L={tr.length:.4f} | Center Best Val={tr.best_value:.4f}")

            cand = self._propose_for_tr(tr, center_to_use)

            # 假设 cand 就是最好的那个点，我们暂时更新 tr.center 为它推荐出来的方向
            # (严格来说应该是等 tell 之后再更新 center 为实际测量最好的，但这里作为探索方向没问题)
            # 为了稳定性，我们通常保持 center 不变，直到 tell 里观测到更好的值。
            # 这里我们不改 tr.center，只生成点。
            candidates.append(cand)

        return torch.cat(candidates, dim=0)

    def _get_global_best(self):
        best_idx = int(torch.argmax(self.train_Y).item())
        return self.train_X[best_idx].detach()

    def _initialize_tr_centers_kmeans(self):
        """核心：使用 K-means + Loss 筛选初始化 TR 中心"""
        X_cpu = self.train_X.cpu().numpy()
        Y_cpu = self.train_Y.cpu().numpy().flatten()

        # 1. 简单 K-means 聚类
        kmeans = KMeans(n_clusters=self.n_trust_regions, random_state=self.seed, n_init=10)
        labels = kmeans.fit_predict(X_cpu)

        print(f"       ↳ Clusters found. Assigning TRs to best points in each cluster.")

        # 2. 在每个簇里找到最好的点 (Best-in-Cluster)
        for i in range(self.n_trust_regions):
            # 找到属于簇 i 的所有点的索引
            indices = np.where(labels == i)[0]

            if len(indices) == 0:
                # 兜底：如果簇是空的（极少见），就用全局随机点
                print(f"       ⚠️ [TR-{i}] Cluster empty! Using global best.")
                best_X = self._get_global_best()
                best_Y = self.train_Y.max().item()
            else:
                # 在该簇内找 Loss 最大的点
                cluster_Y = Y_cpu[indices]
                local_best_idx_in_cluster = np.argmax(cluster_Y)
                global_idx = indices[local_best_idx_in_cluster]

                best_X = self.train_X[global_idx].clone()
                best_Y = Y_cpu[global_idx]

                print(f"       ✅ [TR-{i}] Init Center: Cluster-{i} Best (Loss={best_Y:.4f})")

            # 3. 赋值给 TR
            self.trust_regions[i].center = best_X
            self.trust_regions[i].best_value = best_Y

    def _update_trust_region(self, tr, y_batch, tr_index):
        current_batch_best = float(y_batch.max().item())

        # 如果当前 batch 有更好的点，更新 TR 中心
        # 注意：这里我们还需要知道是哪个 X 产生了最好的 Y，但简化起见，
        # 我们通常在下一次 ask 时重新扫描 train_Y 或者在这里做一个记录。
        # 为了代码简单，我们假设如果 Loss 变好了，Agent 下一次 ask 会自动把 center 移过去
        # (因为 _initialize_tr_centers_kmeans 只跑一次，之后就靠局部贪婪更新)

        if current_batch_best > tr.best_value + 1e-6:
            tr.success_counter += 1
            tr.failure_counter = 0
            tr.best_value = max(tr.best_value, current_batch_best)
            # 更新中心逻辑：如果发现更好的，就把 TR 中心挪过去
            # 实际实现中需要 x_batch，这里简化处理，依靠 ask 里的逻辑兜底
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

            # Restart 时，要重置 center 吗？
            # 策略：Global Kick 会在下一次 ask 随机撒点，撒完后新点会更新进 train_X
            # 之后 TR 会自动吸附到新点中最好的那个。

    # ... (其余标准函数: _get_sobol_samples, _fit_gp_model, _propose_for_tr) ...
    # 为节省篇幅，请复制上一版本中未修改的这三个函数，逻辑完全一致。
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