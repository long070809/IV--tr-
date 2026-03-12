# -*- coding: utf-8 -*-#完成
# optimizer/turbo_agent.py [Fixed Version: Warmup + TR Move + Independent Restart + Strict float64]

import math
import time
import torch
import warnings
import gpytorch

# 🚀 [强制全局设置] 必须在代码执行，确保覆盖所有子模块默认值
gpytorch.settings.cholesky_jitter._global_value = 1e-4
gpytorch.settings.cholesky_max_tries._global_value = 20

from dataclasses import dataclass

from botorch.models import SingleTaskGP
from botorch.models.transforms import Standardize
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch import fit_gpytorch_mll
from botorch.acquisition import qLogNoisyExpectedImprovement
from botorch.acquisition import qLogExpectedImprovement
from botorch.optim import optimize_acqf
from torch.quasirandom import SobolEngine
from gpytorch.utils.errors import NotPSDError
from botorch.acquisition import qUpperConfidenceBound

from config.turbo_settings import DEVICE, DTYPE


@dataclass
class TurboState:
    dim: int
    batch_size: int
    length: float = 1.6
    length_min: float = 0.2
    length_max: float = 1.6
    failure_counter: int = 0
    success_counter: int = 0
    failure_tolerance: int = 8
    success_tolerance: int = 2
    best_value: float = -float("inf")
    restart_triggered: bool = False
    center: torch.Tensor = None


class HeterogeneousTurboAgent:
    def __init__(self, bounds, active_param_names, n_trust_regions=4, batch_size=8, seed=None):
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

        # [逻辑修复 1] Warmup 策略
        if self.dim <= 4:
            # 低维模式: 固定 24 个点 (约 3 轮)
            self.warmup_n = 24
        else:
            # 高维模式: 10 倍维度
            self.warmup_n = 40

        # 兜底：Warmup 点数不能少于 1 个 Batch
        self.warmup_n = max(self.warmup_n, self.total_batch_size)

        print(
            f"    ℹ️ [Agent B: Top-K Diversity] Dim={self.dim}, Batch={self.total_batch_size}, "
            f"TRs={self.n_trust_regions}, Warmup={self.warmup_n}")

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

        # 🚀 [新增] 用于控制只打印一次数据类型检查
        self._dtype_verified = False

    def _verify_dtypes(self, caller="Unknown"):
        """🚀 [新增] 严格检查数据类型是否为 float64"""
        if self.train_X.dtype != torch.float64 or self.train_Y.dtype != torch.float64:
            print(f"    🚨 [FATAL DTYPE ERROR] in {caller}: Expected torch.float64!")
            print(f"       -> train_X: {self.train_X.dtype}, train_Y: {self.train_Y.dtype}")
            raise RuntimeError("Strict float64 enforcement failed. Check your tensor creations!")

        if not self._dtype_verified:
            print(
                f"    🔬 [DTYPE VERIFIED] System is strictly operating in {self.train_X.dtype} mode! (Checked at {caller})")
            self._dtype_verified = True

    def tell(self, x_new, y_new):
        """
        接收观测值并更新 TR 状态
        """
        if not torch.is_tensor(x_new): x_new = torch.tensor(x_new, dtype=DTYPE, device=DEVICE)
        if not torch.is_tensor(y_new): y_new = torch.tensor(y_new, dtype=DTYPE, device=DEVICE)
        x_new = x_new.to(device=DEVICE, dtype=DTYPE)
        y_new = y_new.to(device=DEVICE, dtype=DTYPE).view(-1, 1)

        self.train_X = torch.cat([self.train_X, x_new], dim=0)
        self.train_Y = torch.cat([self.train_Y, y_new], dim=0)

        # 🚀 [新增] 每次收到新数据合并后，立刻进行严格的类型安检
        self._verify_dtypes("tell")

        # [逻辑修复 2] 必须传入 x_sub，否则无法更新 TR 中心
        for i, tr in enumerate(self.trust_regions):
            start_idx = i * self.sub_batch_size
            end_idx = (i + 1) * self.sub_batch_size

            if y_new.shape[0] == self.total_batch_size:
                # 正常 Batch：切片分配
                y_sub = y_new[start_idx:end_idx]
                x_sub = x_new[start_idx:end_idx]  # <--- 获取对应的 X 切片
                self._update_trust_region(tr, x_sub, y_sub, tr_index=i)  # <--- 传入 x_sub
            else:
                # Warmup 或异常 Batch：全量更新共享
                self._update_trust_region(tr, x_new, y_new, tr_index=i)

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
            # [逻辑修复 3] 独立重启逻辑
            if tr.restart_triggered:
                print(f"    🚀 [TR-{i}] Restart Kick! Sampling global points.")
                tr.restart_triggered = False  # 重置标志位
                cand = self._get_sobol_samples(self.sub_batch_size)
                candidates.append(cand)
                continue

            # 正常工作的 TR：使用 GP 建议
            center_to_use = tr.center if tr.center is not None else self._get_global_best()

            # 日志
            print(f"      🔸 [TR-{i}] L={tr.length:.4f} | Center Best Val={tr.best_value:.4f}")

            cand = self._propose_for_tr(tr, center_to_use)
            candidates.append(cand)

        return torch.cat(candidates, dim=0)

    def _get_global_best(self):
        best_idx = int(torch.argmax(self.train_Y).item())
        return self.train_X[best_idx].detach()

    def _initialize_tr_centers_diversity(self):
        """🚀 [算法核心]: 冠军定锚的多盆地空间聚类 (Champion-Anchored Spatial Clustering)"""
        from sklearn.cluster import KMeans
        import numpy as np

        Y_flat = self.train_Y.flatten()
        sorted_indices = torch.argsort(Y_flat, descending=True)  # 从大到小

        # ==========================================
        # 1. 👑 强制定锚：TR-0 永远占据全局最高点 (Champion)
        # ==========================================
        idx_0 = sorted_indices[0]
        self.trust_regions[0].center = self.train_X[idx_0].clone()
        self.trust_regions[0].best_value = Y_flat[idx_0].item()
        print(f"       👑 [TR-0] Anchored to Global Champion (Loss={Y_flat[idx_0].item():.4f})")

        if self.n_trust_regions <= 1:
            return

        # ==========================================
        # 2. 截取前 50% 的潜力点进行聚类 (抛弃物理违规的烂点)
        # ==========================================
        top_k_num = max(self.n_trust_regions * 2, len(sorted_indices) // 2)
        top_indices = sorted_indices[:top_k_num]

        top_X = self.train_X[top_indices].cpu().numpy()
        top_Y = Y_flat[top_indices]

        # 3. K-Means 按空间距离划分盆地
        kmeans = KMeans(n_clusters=self.n_trust_regions, random_state=self.seed, n_init=10)
        labels = kmeans.fit_predict(top_X)

        # ==========================================
        # 4. 🥈 异地寻王：让其他 TR 去不同的盆地找“山大王”
        # ==========================================
        # 全局第一名在 top_X 里的索引就是 0，看看它被分到了哪个簇
        champion_cluster_id = labels[0]

        assigned_trs = 1
        for cluster_id in range(self.n_trust_regions):
            if cluster_id == champion_cluster_id:
                continue  # 这个簇已经被 TR-0 的冠军占领了，跳过

            # 找出属于其他簇的所有点
            cluster_mask = (labels == cluster_id)
            if not np.any(cluster_mask):
                continue

            # 在这个新盆地里，找出 Y 最大的点
            cluster_Y = top_Y[cluster_mask]
            best_idx_in_cluster = torch.argmax(cluster_Y).item()

            # 映射回全局索引
            global_best_idx = top_indices[np.where(cluster_mask)[0][best_idx_in_cluster]]

            self.trust_regions[assigned_trs].center = self.train_X[global_best_idx].clone()
            self.trust_regions[assigned_trs].best_value = Y_flat[global_best_idx].item()

            print(
                f"       🥈 [TR-{assigned_trs}] Assigned Local Best from Distant Basin (Loss={Y_flat[global_best_idx].item():.4f})")
            assigned_trs += 1

        # 5. 兜底防护：万一聚类簇为空（极小概率），按顺序补齐
        while assigned_trs < self.n_trust_regions:
            idx = sorted_indices[assigned_trs]
            self.trust_regions[assigned_trs].center = self.train_X[idx].clone()
            self.trust_regions[assigned_trs].best_value = Y_flat[idx].item()
            print(f"       ⚠️ [TR-{assigned_trs}] Fallback to Rank-{assigned_trs + 1} (Loss={Y_flat[idx].item():.4f})")
            assigned_trs += 1

    def _update_trust_region(self, tr, x_batch, y_batch, tr_index):
        """
        [Fix] 增加了 x_batch 参数，用于移动 TR 中心
        """
        current_batch_best_val = float(y_batch.max().item())
        current_batch_best_idx = int(torch.argmax(y_batch).item())

        # 动态 Center 更新逻辑：
        if current_batch_best_val > tr.best_value + 1e-6:
            tr.success_counter += 1
            tr.failure_counter = 0
            tr.best_value = max(tr.best_value, current_batch_best_val)

            # [关键修复] 如果发现更好的，更新 Center！
            tr.center = x_batch[current_batch_best_idx].clone()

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

            # 重启时：重置参数
            tr.length = 0.8
            tr.failure_counter = 0
            tr.success_counter = 0

            # 彻底的硬重启
            tr.best_value = -float("inf")
            tr.restart_triggered = True

    def _get_sobol_samples(self, n_samples):
        return self.sobol.draw(n_samples).to(dtype=DTYPE, device=DEVICE)

    def _fit_gp_model(self):
        outcome_tf = Standardize(m=1)
        # 🚀 [修改] 这里是关键！必须强制 GP 模型也使用 DTYPE (float64)
        self.model = SingleTaskGP(self.train_X, self.train_Y, outcome_transform=outcome_tf).to(device=DEVICE,
                                                                                               dtype=DTYPE)

        mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fit_gpytorch_mll(mll)
            except NotPSDError:
                pass
            except Exception:
                pass
#qucb采样


    def _propose_for_tr(self, tr, center):
        """
        🚀 [重构为 Discrete Thompson Sampling]
        原版 TuRBO 的灵魂：抛弃缓慢的 qUCB 梯度联合优化，
        采用高密度的 Sobol 离散采样 + 后验概率抽样，极大提升大 Batch Size 下的生成速度和多样性。
        """
        n_cands = tr.batch_size

        # 1. 确定信任域的搜索边界
        '''
        weights = torch.ones(self.dim, device=DEVICE, dtype=DTYPE)
        tr_lb = torch.clamp(center - weights * tr.length / 2.0, 0.0, 1.0)
        tr_ub = torch.clamp(center + weights * tr.length / 2.0, 0.0, 1.0)
        '''

        try:
            # BoTorch 的 SingleTaskGP 默认开启了 ARD
            ard_lengthscales = self.model.covar_module.base_kernel.lengthscale.squeeze().detach()

            # 2. 归一化权重：让所有权重的几何平均数/算术平均数在 1 附近
            # Lengthscale 越大 -> 参数越不敏感 -> 探索步长应该越大
            weights = ard_lengthscales / ard_lengthscales.mean()

            # 3. 截断保护：防止在极度病态的物理空间中权重无限放大或缩小
            # 限制在一个合理的拉伸比例内（例如最长边不能超过最短边的 100 倍）
            weights = torch.clamp(weights, 0.1, 10.0)

            # print(f"      [ARD] Extracted Weights Min: {weights.min().item():.3f}, Max: {weights.max().item():.3f}")
        except Exception as e:
            # 如果提取失败（极小概率），兜底回退到均匀权重
            weights = torch.ones(self.dim, device=DEVICE, dtype=DTYPE)

            # 4. 生成超长方体 (Hyper-rectangle) 的搜索边界
        tr_lb = torch.clamp(center - weights * tr.length / 2.0, 0.0, 1.0)
        tr_ub = torch.clamp(center + weights * tr.length / 2.0, 0.0, 1.0)

        # 2. 在信任域内撒下密集的候选点 (维度越高，撒点越多，最大 5000)
        n_raw_samples = min(5000, max(2000, 200 * self.dim))

        # 使用 Sobol 生成 [0, 1] 的均匀点，并缩放到当前 TR 的 [tr_lb, tr_ub] 范围内
        raw_X = self.sobol.draw(n_raw_samples).to(dtype=DTYPE, device=DEVICE)
        X_cand = tr_lb + (tr_ub - tr_lb) * raw_X

        # 3. 执行 Thompson Sampling (汤普森采样)
        # 核心：直接向 GP 模型要 n_cands 个“平行宇宙”的函数预测
        with torch.no_grad():  # 不需要梯度，速度极快
            # 计算这 n_raw_samples 个点的后验分布
            posterior = self.model.posterior(X_cand)

            # rsample 的形状: (n_cands, n_raw_samples, 1)
            # 我们直接抽出 n_cands (即 batch_size) 组样本
            ts_samples = posterior.rsample(sample_shape=torch.Size([n_cands])).squeeze(-1)

        # 4. 在每个“平行宇宙”里，挑出预测值最大的那个点的索引
        # best_indices 形状为 (n_cands,)
        best_indices = torch.argmax(ts_samples, dim=1)

        # 5. 取出这些点作为最终交给 SPICE 去跑的候选点
        cand = X_cand[best_indices]

        return cand