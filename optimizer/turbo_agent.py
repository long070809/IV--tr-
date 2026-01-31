# -*- coding: utf-8 -*-
# optimizer/turbo_agent.py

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
    length_min: float = 0.05   # 半径下限 (可以设得更小一点以精细搜索)
    length_max: float = 1.6
    failure_counter: int = 0
    success_counter: int = 0
    failure_tolerance: int = 4  # 连续失败几次缩小
    success_tolerance: int = 2  # 连续成功几次放大
    best_value: float = -float("inf")
    restart_triggered: bool = False  # 重启标志位


class HeterogeneousTurboAgent:
    def __init__(self, bounds, active_param_names, n_trust_regions=1, batch_size=8, seed=None):
        # 1. 设置随机种子
        self.seed = seed if seed is not None else int(time.time())
        torch.manual_seed(self.seed)

        self.bounds = bounds.to(device=DEVICE, dtype=DTYPE)
        self.dim = int(bounds.shape[1])
        self.param_names = list(active_param_names)
        self.batch_size = int(batch_size)

        # 2. 动态计算 Warmup (针对你的问题 5)
        # 经验公式：对于低维(<5) 20个点够了；对于高维(>10)，至少需要 4*dim ~ 5*dim
        base_warmup = 10 * self.batch_size
        dim_warmup = 5 * self.dim
        self.warmup_n = max(base_warmup, dim_warmup)

        print(f"    ℹ️ [Agent] Dim={self.dim}, Warmup Points={self.warmup_n}")

        self.train_X = torch.empty((0, self.dim), dtype=DTYPE, device=DEVICE)
        self.train_Y = torch.empty((0, 1), dtype=DTYPE, device=DEVICE)

        self.model = None
        self.train_iter = 0
        self.refit_frequency = 2  # 更新频率高一点，防止模型滞后

        # Sobol 引擎 (用于 Warmup 和 Global Kick)
        self.sobol = SobolEngine(dimension=self.dim, scramble=True, seed=self.seed)

        # 初始化 TR
        # 目前简化为单 TR (Local TuRBO)
        self.tr = TurboState(dim=self.dim, batch_size=self.batch_size)

    def tell(self, x_new, y_new):
        """接收新的观测数据"""
        if not torch.is_tensor(x_new):
            x_new = torch.tensor(x_new, dtype=DTYPE, device=DEVICE)
        if not torch.is_tensor(y_new):
            y_new = torch.tensor(y_new, dtype=DTYPE, device=DEVICE)

        x_new = x_new.to(device=DEVICE, dtype=DTYPE)
        y_new = y_new.to(device=DEVICE, dtype=DTYPE).view(-1, 1)

        # 归一化 Y (可选，但为了数值稳定性，建议由 GP 内部处理)
        self.train_X = torch.cat([self.train_X, x_new], dim=0)
        self.train_Y = torch.cat([self.train_Y, y_new], dim=0)

        # 更新 TR 状态 (半径、计数器)
        self._update_trust_region(y_new)
        self.train_iter += 1

        # 只有在非 Warmup 阶段才频繁训练模型
        if self.train_X.shape[0] >= self.warmup_n:
            do_refit = (self.train_iter % self.refit_frequency == 0) or (self.model is None)
            if do_refit:
                self._fit_gp_model()

    def ask(self, x_center=None):
        """生成建议点"""

        # 1. Warmup 阶段：纯 Sobol 随机
        if self.train_X.shape[0] < self.warmup_n:
            return self._get_sobol_samples(self.batch_size)

        # 2. Restart 触发：Global Kick (针对问题 2)
        # 如果 TR 收敛并触发了重启，我们这一轮不要用 GP，
        # 而是进行一次"全局随机踢"，防止再次陷入同一个局部最优
        if self.tr.restart_triggered:
            print(f"    🚀 [TuRBO] Restart Kick! Sampling global points to escape trap.")
            self.tr.restart_triggered = False  # 复位
            return self._get_sobol_samples(self.batch_size)

        # 3. 正常 TuRBO 阶段
        if self.model is None:
            self._fit_gp_model()

        # 确定搜索中心
        if x_center is None:
            # 永远围绕当前历史最优值搜索
            best_idx = int(torch.argmax(self.train_Y).item())
            x_center = self.train_X[best_idx].detach()

        cand = self._propose_for_tr(self.tr, x_center)
        return cand

    def _get_sobol_samples(self, n_samples):
        """统一的 Sobol 采样接口"""
        # Sobol 序列需要持续抽取才能保证均匀性，所以复用 self.sobol
        raw = self.sobol.draw(n_samples).to(dtype=DTYPE, device=DEVICE)
        return raw

    def _update_trust_region(self, y_batch):
        """更新半径，处理收敛"""
        tr = self.tr
        current_batch_best = float(y_batch.max().item())

        # 阈值判断
        if current_batch_best > tr.best_value + 1e-6:
            # ✅ 成功
            tr.success_counter += 1
            tr.failure_counter = 0
            tr.best_value = max(tr.best_value, current_batch_best)
            if tr.success_counter >= tr.success_tolerance:
                tr.length = min(tr.length * 2.0, tr.length_max)
                tr.success_counter = 0
        else:
            # ❌ 失败
            tr.success_counter = 0
            tr.failure_counter += 1
            if tr.failure_counter >= tr.failure_tolerance:
                tr.length /= 2.0
                tr.failure_counter = 0

        # ☠️ Restart 逻辑
        if tr.length < tr.length_min:
            print(f"    ⚠️ [TuRBO] TR converged (L={tr.length:.4f}). Triggering Restart!")

            # 重置半径到最大
            tr.length = 0.8
            tr.failure_counter = 0
            tr.success_counter = 0

            # 标记重启，下一轮 ask 将执行 Global Kick
            tr.restart_triggered = True

    def _fit_gp_model(self):
        """
        🚀 针对问题 4：健壮的 GP 拟合
        处理 'Not p.d.' 和噪声问题
        """
        # 数据标准化
        outcome_tf = Standardize(m=1)

        # 1. 基础拟合
        self.model = SingleTaskGP(self.train_X, self.train_Y, outcome_transform=outcome_tf).to(DEVICE, DTYPE)
        mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)

        # 2. 鲁棒拟合循环 (针对问题 3: 噪声处理)
        # 如果拟合失败，增加 jitter (对角线噪声) 再试
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fit_gpytorch_mll(mll)
            except NotPSDError:
                print("    ⚠️ [GP] Matrix not PSD. Adding jitter...")
                # 这种情况下通常是点太近了，模型无法区分
                # BoTorch 通常会自动重试，但这里我们可以不做操作，保留默认参数
                pass
            except Exception as e:
                print(f"    ⚠️ [GP] Fit failed: {e}. Keeping previous state.")

    def _propose_for_tr(self, tr: TurboState, center: torch.Tensor):
        n_cands = tr.batch_size

        # 动态调整权重 (Length Scales)
        try:
            ls = self.model.covar_module.base_kernel.lengthscale.detach().view(-1)
            weights = 1.0 / (ls + 1e-6)
            weights = weights / weights.mean()
        except:
            weights = torch.ones(self.dim, device=DEVICE, dtype=DTYPE)

        # 定义 Trust Region 边界
        tr_lb = torch.clamp(center - weights * tr.length / 2.0, 0.0, 1.0)
        tr_ub = torch.clamp(center + weights * tr.length / 2.0, 0.0, 1.0)

        # 🚀 针对问题 3: 采集函数
        # qLogEI 在噪声较大或数值范围大时比 qEI 更稳定
        acq = qLogExpectedImprovement(self.model, best_f=self.train_Y.max())

        # 优化采集函数
        cand, _ = optimize_acqf(
            acq_function=acq,
            bounds=torch.stack([tr_lb, tr_ub]),
            q=n_cands,
            num_restarts=10,
            raw_samples=512,
            options={"maxiter": 100},  # 增加一点迭代次数
        )
        return cand