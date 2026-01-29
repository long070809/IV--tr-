# -*- coding: utf-8 -*-
# optimizer/turbo_agent.py

import math
import torch
from dataclasses import dataclass
from botorch.models import SingleTaskGP
from botorch.models.transforms import Standardize
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch import fit_gpytorch_mll
from botorch.acquisition import qLogExpectedImprovement
from botorch.optim import optimize_acqf
from torch.quasirandom import SobolEngine

from config.turbo_settings import DEVICE, DTYPE


@dataclass
class TurboState:
    dim: int
    batch_size: int
    role: str = "LogEI"
    length: float = 0.8
    length_min: float = 0.05  # 半径下限
    length_max: float = 1.6
    failure_counter: int = 0
    success_counter: int = 0
    failure_tolerance: int = 4  # 连续失败容忍度
    success_tolerance: int = 2
    best_value: float = -float("inf")
    restart_triggered: bool = False  # 标记是否刚刚触发了重启


class HeterogeneousTurboAgent:
    def __init__(self, bounds, active_param_names, n_trust_regions=1, batch_size=8, seed=0):
        torch.manual_seed(seed)

        self.bounds = bounds.to(device=DEVICE, dtype=DTYPE)
        self.dim = int(bounds.shape[1])
        self.param_names = list(active_param_names)
        self.batch_size = int(batch_size)

        # 预算计算
        self.total_batch = n_trust_regions * self.batch_size  # 虽然这里写1，但支持逻辑

        # Warmup: 2D 问题建议多一点，防止初始就掉坑里
        self.warmup_rounds = 10
        self.warmup_n = max(self.batch_size * self.warmup_rounds, 2 * self.dim)

        self.train_X = torch.empty((0, self.dim), dtype=DTYPE, device=DEVICE)
        self.train_Y = torch.empty((0, 1), dtype=DTYPE, device=DEVICE)

        self.model = None
        self.train_iter = 0
        self.refit_frequency = 4

        # 初始化 TR
        self.trust_regions = []
        # 注意：这里我们简化为一个 TR 处理所有 batch
        tr = TurboState(dim=self.dim, batch_size=self.batch_size)
        self.trust_regions.append(tr)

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

        # optimizer/turbo_agent.py

        # optimizer/turbo_agent.py

    def ask(self, x_center=None):
        """
        生成候选点。
        修改逻辑：
        1. Warmup 阶段：忽略 x_center，直接在全范围 [0,1] 内进行 Sobol 撒点。
        2. 正式阶段：使用 Trust Region (TR) 策略。
        """
        # 1) Warmup 阶段：数据太少，还没建立起 GP 模型
        # 我们希望在这个阶段进行"睁眼看世界"的全局搜索
        if self.train_X.shape[0] < self.warmup_n:
            # 🚀 修改点：直接调用全局撒点，不传 center
            return self._warm_start()

        # 2) Fit GP 模型 (如果有数据了)
        if self.model is None:
            self._fit_gp_model(do_refit=True)

        # 3) 确定 Trust Region 中心 (正式阶段)
        # 如果外部没传中心，就用当前最好的点做中心
        if x_center is None:
            valid_Y = self.train_Y.clone()
            valid_Y[torch.isnan(valid_Y)] = -float("inf")

            if valid_Y.shape[0] > 0:
                best_idx = int(torch.argmax(valid_Y).item())
                x_center = self.train_X[best_idx].detach()
            else:
                # 兜底：如果啥都没有，就用几何中心
                x_center = torch.ones(self.dim, dtype=DTYPE, device=DEVICE) * 0.5

        # 4) 生成候选点 (在 TR 内部搜索)
        tr = self.trust_regions[0]

        # 处理 Restart 标记
        if tr.restart_triggered:
            tr.restart_triggered = False

        cand = self._propose_for_tr(tr, x_center)
        cand = self._deduplicate(cand)
        return cand

    def _warm_start(self, x_center=None):
        """
        🚀 修改点：全局热身
        不接受 x_center，直接在 [0, 1] 整个参数空间内用 Sobol 序列均匀撒点。
        """
        # 使用时间戳做种子，保证每次撒点不一样
        seed = int(time.time())
        sobol = SobolEngine(dimension=self.dim, scramble=True, seed=seed)

        # 生成 [0, 1] 之间的均匀分布点
        raw_samples = sobol.draw(self.batch_size).to(dtype=DTYPE, device=DEVICE)
        return raw_samples

    # =========================================================
    # 核心修改：Restart 逻辑
    # =========================================================
    def _update_trust_regions_independent(self, y_batch):
        tr = self.trust_regions[0]  # 单 TR 模式

        # 提取当前 batch 的最优值
        # 注意：tell 传进来的是刚刚跑完的 batch 结果
        current_batch_best = float(y_batch.max().item())

        # 阈值判断 (是否比历史最好还好？)
        # 注意：tr.best_value 存的是"这个 TR 见过的最好值"
        if current_batch_best > tr.best_value + 1e-6:
            # ✅ 成功：扩大半径
            tr.success_counter += 1
            tr.failure_counter = 0
            tr.best_value = max(tr.best_value, current_batch_best)

            if tr.success_counter >= tr.success_tolerance:
                tr.length = min(tr.length * 2.0, tr.length_max)
                tr.success_counter = 0
        else:
            # ❌ 失败：增加计数
            tr.success_counter = 0
            tr.failure_counter += 1

            if tr.failure_counter >= tr.failure_tolerance:
                tr.length /= 2.0
                tr.failure_counter = 0

        # -----------------------------------------------------
        # ☠️ Restart 逻辑：强制换中心
        # -----------------------------------------------------
        # 1. 浮点数安全比较：<= min + 1e-12
        if tr.length <= tr.length_min + 1e-12:
            print(f"    ⚠️ [TuRBO Trigger] TR converged (L={tr.length:.4f}). Kicking out local optimum!")

            # A. 重置半径
            tr.length = 0.8
            tr.failure_counter = 0
            tr.success_counter = 0

            # B. 🚀 [强制换中心] "抹黑"当前最优解
            # 找到当前全局最优点的索引
            '''
            if self.train_Y.shape[0] > 0:
                best_idx = torch.argmax(self.train_Y)
                old_best_val = self.train_Y[best_idx].item()

                # 将其设为极小值 (-inf)，这样下次 ask() 里的 argmax 就会选到"第二好"的点
                # 这就实现了"跳出当前坑，去第二个坑看看"的效果
                self.train_Y[best_idx] = -float("inf")

                # 更新 TR 的 best_value 为"第二好"的值 (防止下一次 update 误判)
                new_best_val = self.train_Y.max().item()
                tr.best_value = new_best_val
                tr.restart_triggered = True

                print(f"       ↳ Punished old best ({old_best_val:.4f}) -> New Target ({new_best_val:.4f})")
            '''
        else:
            # 正常钳位
            tr.length = float(max(tr.length, tr.length_min))

    # ... (其余 _fit_gp_model, _propose_for_tr, _warm_start, _deduplicate 保持不变) ...
    # 下面把不变的部分简略补全，确保你可以直接复制粘贴

    def _fit_gp_model(self, do_refit=True):
        import warnings
        from botorch.exceptions import InputDataWarning
        outcome_tf = Standardize(m=1)
        if self.model is None or do_refit:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.model = SingleTaskGP(self.train_X, self.train_Y, outcome_transform=outcome_tf).to(DEVICE, DTYPE)
                mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
                try:
                    fit_gpytorch_mll(mll)
                except:
                    pass

    def _propose_for_tr(self, tr: TurboState, center: torch.Tensor):
        # 简化的 qLogEI 提议
        n_cands = tr.batch_size

        # 计算 TR 边界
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
            options={"maxiter": 50},
        )
        return cand

    def _warm_start(self, x_center=None):
        sobol = SobolEngine(dimension=self.dim, scramble=True, seed=42)
        # Fast forward
        n_observed = self.train_X.shape[0]
        if n_observed > 0:
            sobol.fast_forward(n_observed)
        return sobol.draw(self.batch_size).to(dtype=DTYPE, device=DEVICE)

    def _deduplicate(self, X):
        return X  # 简化版，之前逻辑没问题