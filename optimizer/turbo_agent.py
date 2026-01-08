# -*- coding: utf-8 -*-
import torch
import numpy as np
from scipy.stats import qmc
from botorch.acquisition import qLogExpectedImprovement
from botorch.optim import optimize_acqf

# 导入配置和模块
from config.turbo_settings import *
from optimizer.surrogate import create_gp_model
from optimizer.gatekeeper import Gatekeeper
from config.device_setup import PARAM_MODULES, PARAM_NAMES, STAGE_MILESTONES

# =========================================================
# 1. 全局辅助：建立参数名与索引的映射
# =========================================================
PARAM_NAME_TO_IDX = {name: i for i, name in enumerate(PARAM_NAMES)}
PARAM_GROUPS = {}
for module_name, params_dict in PARAM_MODULES.items():
    indices = [PARAM_NAME_TO_IDX[p] for p in params_dict.keys()]
    PARAM_GROUPS[module_name] = indices


class TurboState:
    """信赖域状态管理 (标准 TuRBO 逻辑)"""

    def __init__(self, dim, center):
        self.dim = dim
        self.center = center
        self.length = 0.1  # 初始信赖域半径
        self.length_min = 0.5 ** 7
        self.length_max = 1.6
        self.failure_counter = 0
        self.success_counter = 0
        self.center_y_val = -float("inf")

    def update(self, Y_next):
        # 如果找到了更好的点 (Maximization)
        if Y_next.max() > self.center_y_val + 1e-3:
            self.success_counter += 1
            self.failure_counter = 0
        else:
            self.success_counter = 0
            self.failure_counter += 1

        # 动态调整半径
        if self.success_counter >= 3:
            self.length = min(self.length * 2.0, self.length_max)
            self.success_counter = 0
        elif self.failure_counter >= 5:
            self.length /= 2.0
            self.failure_counter = 0

        if self.length < self.length_min:
            self.length = 0.1  # 重启信赖域


class TurboAgent:
    def __init__(self, spice_driver):
        self.driver = spice_driver
        self.gatekeeper = Gatekeeper(spice_driver)

        # 数据集
        self.train_X = torch.empty(0, PARAM_DIM, dtype=DTYPE, device=DEVICE)
        self.train_Y = torch.empty(0, 1, dtype=DTYPE, device=DEVICE)
        self.trust_regions = []

        # SDR 约束 (搜索空间缩减)
        self.sdr_lb = torch.zeros(PARAM_DIM, dtype=DTYPE, device=DEVICE)
        self.sdr_ub = torch.ones(PARAM_DIM, dtype=DTYPE, device=DEVICE)

        # 阶段管理状态
        self.current_stage = 1
        self.iteration_count = 0

    def init_samples(self):
        """LHS 初始化：生成全维度样本，Driver 会负责物理锚定"""
        if USE_LHS_INIT:
            print(f"🚀 [Init] Running LHS Sampling (n={N_INIT})...")
            sampler = qmc.LatinHypercube(d=PARAM_DIM)
            sample = sampler.random(n=N_INIT)
            x_tensor = torch.tensor(sample, dtype=DTYPE, device=DEVICE)
        else:
            x_tensor = torch.rand(N_INIT, PARAM_DIM, dtype=DTYPE, device=DEVICE)

        print(f"    Running initial simulations ({N_INIT})...")
        y_list = []
        for i, x in enumerate(x_tensor):
            # 1. 跑全量 High-Fi (Driver 会根据任务自动锁死噪声参数)
            result_dict = self.driver.run_multidelity(x, fidelity='high')

            # 2. 计算标量 Loss (初始化时 Stage=1, 重点关注 CV)
            loss_scalar = self._compute_geometry_balanced_loss(result_dict)

            # TuRBO 是最大化目标，所以 Loss 取负
            y_list.append(-loss_scalar)
            if i % 5 == 0: print(f"    Init {i}/{N_INIT} done.")

        self.train_X = x_tensor
        self.train_Y = torch.tensor(y_list, dtype=DTYPE, device=DEVICE).unsqueeze(-1)
        self._init_trust_regions()

    def _init_trust_regions(self):
        if len(self.train_Y) == 0: return
        best_idx = self.train_Y.argmax()
        center = self.train_X[best_idx]
        center_y = self.train_Y[best_idx].item()
        self.trust_regions = []
        for _ in range(N_TRUST_REGIONS):
            tr = TurboState(PARAM_DIM, center)
            tr.center_y_val = center_y
            self.trust_regions.append(tr)

    def set_sdr_bounds(self, lb_norm, ub_norm):
        self.sdr_lb = lb_norm
        self.sdr_ub = ub_norm
        print(f"🔒 [SDR] 搜索空间已缩减/更新。")

    # =================================================================
    # [核心] GBS-Loss 计算 (阶段感知加权)
    # =================================================================
    def _compute_geometry_balanced_loss(self, result_dict):
        """根据当前 Stage，将 Driver 返回的字典转换为标量 Loss"""
        if not isinstance(result_dict, dict):
            return float(result_dict)  # 容错

        # 获取各部分误差 (Key 必须与 SpiceDriver 一致)
        e_cv = result_dict.get('cv_macro', 0.0)
        e_long = result_dict.get('long', 0.0)
        e_short = result_dict.get('short', 0.0)
        e_narrow = result_dict.get('narrow', 0.0)
        e_small = result_dict.get('small', 0.0)

        # 动态权重分配 (Physical Curriculum Learning)
        if self.current_stage == 1:
            # Stage 1: 只修 CV (地基)
            weights = [100.0, 0.0, 0.0, 0.0, 0.0]
        elif self.current_stage == 2:
            # Stage 2: 修 Long DC (锚定 CV)
            weights = [0.0, 100.0, 0.0, 0.0, 0.0]
        elif self.current_stage == 3:
            # Stage 3: 修 Short (锚定 Long)
            weights = [0.0, 20.0, 80.0, 0.0, 0.0]
        elif self.current_stage == 4:
            # Stage 4: 修 Narrow (锚定 Long)
            weights = [0.0, 20.0, 0.0, 80.0, 0.0]
        elif self.current_stage == 5:
            # Stage 5: 修 Small (锚定 Long)
            weights = [0.0, 10.0, 0.0, 0.0, 90.0]
        else:
            # Stage 6: 全局微调
            weights = [0.0, 50.0, 30.0, 30.0, 20.0]

        # 构造 Tensor
        error_tensor = torch.tensor([e_cv, e_long, e_short, e_narrow, e_small], device=DEVICE)
        weight_tensor = torch.tensor(weights, device=DEVICE)
        weighted_errors = error_tensor * weight_tensor

        # Softmax 聚合 (最差情况优先)
        beta = 10.0
        softmax_val = (1.0 / beta) * torch.logsumexp(beta * weighted_errors, dim=0)

        # 加上正则项防止非主导项梯度消失
        alpha = 0.1
        total_loss = softmax_val + alpha * weighted_errors.sum()

        return total_loss.item()

    # =================================================================
    # [核心] 纯粹的 ARD 权重计算 (无需 Masking)
    # =================================================================
    def calculate_anisotropic_weights(self, lengthscales, gp_model, train_x):
        """
        计算子空间的 ARD 权重。
        因为传入的是 Sliced Data，所以这里不需要做 Masking，直接算灵敏度即可。
        """
        # 1. 基础敏感度 (Lengthscale 越小越敏感)
        sensitivity = 1.0 / (lengthscales + 1e-6)

        # 2. EMA 平滑 (处理维度匹配问题)
        if not hasattr(self, 'ema_sensitivity') or self.ema_sensitivity.shape != sensitivity.shape:
            self.ema_sensitivity = sensitivity
        else:
            self.ema_sensitivity = 0.8 * self.ema_sensitivity + 0.2 * sensitivity

        # 3. 归一化 (Power Warping)
        tau = 1.0
        raw_weights = self.ema_sensitivity / self.ema_sensitivity.mean()
        weights = raw_weights.pow(1.0 / tau)
        weights = weights / weights.mean()

        # 4. 限幅
        weights = torch.clamp(weights, min=0.1, max=10.0)

        # 5. 置信度门控 (Uncertainty Gating)
        if gp_model is not None and train_x is not None:
            with torch.no_grad():
                posterior = gp_model.posterior(train_x)
                avg_std = posterior.variance.sqrt().mean().item()

            if avg_std > 0.2:
                alpha = min(1.0, (avg_std - 0.05) / 0.15)
                weights = (1 - alpha) * weights + alpha * torch.ones_like(weights)

        return weights

    # =================================================================
    # [核心] 优化迭代 (Subspace BO)
    # =================================================================
    def step(self):
        # 1. 阶段里程碑更新
        self.iteration_count += 1
        new_stage = 6
        sorted_milestones = sorted(STAGE_MILESTONES.items())
        for stage_num, limit_iter in sorted_milestones:
            if self.iteration_count <= limit_iter:
                new_stage = stage_num
                break

        if new_stage != self.current_stage:
            print(f"\n⚡⚡ [Stage Switch] Iter {self.iteration_count}: Entering Stage {new_stage} ⚡⚡")
            self.current_stage = new_stage

        print(f"🔄 Iter {self.iteration_count} | Stage {self.current_stage} | TRs: {len(self.trust_regions)}")

        # =========================================================
        # [Step A] 子空间投影 (Subspace Slicing)
        # 目的：只拿出当前 Stage 关心的参数列去训练 GP，避免 80 维维度灾难
        # =========================================================

        # 确定激活组
        active_group_names = []
        if self.current_stage == 1:
            active_group_names = ['cv_cgg']
        elif self.current_stage == 2:
            active_group_names = ['large']
        elif self.current_stage == 3:
            active_group_names = ['short']
        elif self.current_stage == 4:
            active_group_names = ['narrow']
        elif self.current_stage == 5:
            active_group_names = ['small']
        else:
            active_group_names = ['large', 'short', 'narrow', 'small']  # Global

        # 收集并排序索引
        active_indices = []
        for name in active_group_names:
            if name in PARAM_GROUPS:
                active_indices.extend(PARAM_GROUPS[name])
        active_indices = sorted(list(set(active_indices)))
        idx_tensor = torch.tensor(active_indices, dtype=torch.long, device=DEVICE)

        # 数据切片 (Train GP on Subspace)
        sub_train_X = self.train_X.index_select(1, idx_tensor)

        # 拟合子空间 GP
        if len(self.train_Y) > 0:
            model = create_gp_model(sub_train_X, self.train_Y, use_warping=USE_INPUT_WARPING)
        else:
            return

        # =========================================================
        # [Step B] 子空间优化 (Optimization in Subspace)
        # =========================================================
        candidates = torch.empty(0, PARAM_DIM, dtype=DTYPE, device=DEVICE)

        for tr in self.trust_regions:
            # 获取子空间的 Lengthscales
            if hasattr(model.covar_module, 'base_kernel') and hasattr(model.covar_module.base_kernel, 'lengthscale'):
                sub_lengthscales = model.covar_module.base_kernel.lengthscale.squeeze().detach().clone()
            else:
                sub_lengthscales = torch.ones(len(active_indices), device=DEVICE)

            # 计算子空间权重
            sub_weights = self.calculate_anisotropic_weights(sub_lengthscales, model, sub_train_X)

            # 投影信赖域中心
            center_full = tr.center
            center_sub = center_full.index_select(0, idx_tensor)

            # 计算子空间边界
            tr_lb_sub = center_sub - (tr.length * sub_weights) / 2.0
            tr_ub_sub = center_sub + (tr.length * sub_weights) / 2.0

            sdr_lb_sub = self.sdr_lb.index_select(0, idx_tensor)
            sdr_ub_sub = self.sdr_ub.index_select(0, idx_tensor)

            combined_lb = torch.max(tr_lb_sub, sdr_lb_sub)
            combined_ub = torch.min(tr_ub_sub, sdr_ub_sub)

            # 冲突回退
            invalid_indices = combined_lb >= combined_ub
            if invalid_indices.any():
                combined_lb[invalid_indices] = tr_lb_sub[invalid_indices]
                combined_ub[invalid_indices] = tr_ub_sub[invalid_indices]

            combined_lb = torch.clamp(combined_lb, 0.0, 1.0)
            combined_ub = torch.clamp(combined_ub, 0.0, 1.0)

            # 采集函数优化
            acq = qLogExpectedImprovement(model, best_f=self.train_Y.max())

            try:
                X_cand_sub, _ = optimize_acqf(
                    acq,
                    bounds=torch.stack([combined_lb, combined_ub]),
                    q=BATCH_SIZE,
                    num_restarts=5,
                    raw_samples=256,
                    options={"batch_limit": 5, "maxiter": 200}
                )
            except Exception:
                X_cand_sub = torch.rand(BATCH_SIZE, len(active_indices), device=DEVICE)

            # =========================================================
            # [Step C] 参数重组 (Reconstruction)
            # 策略：新参数 = 优化后的子空间参数 + 锁死的中心点背景参数
            # =========================================================
            # 1. 复制当前的中心点 (80维) 作为底板
            X_cand_full = center_full.repeat(len(X_cand_sub), 1).clone()

            # 2. 将优化好的子空间参数填回去
            for i, col_idx in enumerate(active_indices):
                X_cand_full[:, col_idx] = X_cand_sub[:, i]

            candidates = torch.cat([candidates, X_cand_full])

        # =========================================================
        # [Step D] 多保真度筛选 (Multifidelity Screening)
        # =========================================================
        valid_X = []
        valid_Y = []
        LOW_FI_THRESHOLD = 300.0

        # 确定 Low-Fi 任务
        current_low_tasks = []
        if self.current_stage == 1:
            current_low_tasks = ['cv_cgg']  # 注意 key 必须和 device_setup 一致
        elif self.current_stage == 2:
            current_low_tasks = ['large']
        elif self.current_stage == 3:
            current_low_tasks = ['short']
        elif self.current_stage == 4:
            current_low_tasks = ['narrow']
        elif self.current_stage == 5:
            current_low_tasks = ['small']
        else:
            current_low_tasks = ['large', 'short']

        for cand in candidates:
            # Gatekeeper 物理检查
            passed_physics, penalty_val = self.gatekeeper.screen(cand,
                                                                 gp_model=model)  # 注意 gatekeeper 可能需要适配 80 维 gp，但这里 model 是 20 维，暂时忽略或 gatekeeper 只做 rule check
            if not passed_physics:
                valid_X.append(cand)
                valid_Y.append(penalty_val)
                continue

            # 1. 运行 Low-Fi (Agent 指定任务)
            low_fi_res = self.driver.run_multidelity(
                cand,
                fidelity='low',
                active_tasks=current_low_tasks
            )
            loss_low = low_fi_res['loss']

            # 2. 阈值判断
            if loss_low < LOW_FI_THRESHOLD:
                # 3. 运行 High-Fi (Driver 默认跑全量，且会自动进行物理锚定)
                high_fi_dict = self.driver.run_multidelity(cand, fidelity='high')

                # 4. 计算 GBS-Loss
                scalar_loss = self._compute_geometry_balanced_loss(high_fi_dict)

                valid_Y.append(-scalar_loss)
                print(f"  ✅ Pass: Low={loss_low:.1f} -> High={scalar_loss:.4f}")
            else:
                penalty_score = -loss_low * 1.1
                valid_Y.append(penalty_score)

            valid_X.append(cand)

        # =========================================================
        # [Step E] 更新数据与信赖域
        # =========================================================
        if len(valid_X) > 0:
            X_new = torch.stack(valid_X)
            if isinstance(valid_Y, list):
                Y_vals = [y if torch.is_tensor(y) else torch.tensor(y, device=DEVICE) for y in valid_Y]
                Y_new = torch.stack(Y_vals).view(-1, 1)
            else:
                Y_new = valid_Y.view(-1, 1)

            self.train_X = torch.cat([self.train_X, X_new])
            self.train_Y = torch.cat([self.train_Y, Y_new])

            for tr in self.trust_regions:
                tr.update(Y_new)
                if Y_new.max().item() > tr.center_y_val:
                    best_idx_batch = Y_new.argmax()
                    tr.center = X_new[best_idx_batch]
                    tr.center_y_val = Y_new.max().item()

        print(f"Current Best Loss: {-self.train_Y.max().item():.5f}")