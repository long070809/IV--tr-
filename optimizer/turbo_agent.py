import torch
from scipy.stats import qmc
from botorch.acquisition import qLogExpectedImprovement
from botorch.optim import optimize_acqf

# 导入配置和模块
from config.turbo_settings import *
from optimizer.surrogate import create_gp_model
from optimizer.gatekeeper import Gatekeeper


class TurboState:
    """信赖域状态管理"""

    def __init__(self, dim, center):
        self.dim = dim
        self.center = center
        self.length = 0.1 ## 当前信赖域半径
        self.length_min = 0.1 ** 3
        self.length_max = 1.6
        self.failure_counter = 0
        self.success_counter = 0
        self.center_y_val = -float("inf")

    def update(self, Y_next):
        if Y_next.max() > self.center_y_val + 1e-3:
            self.success_counter += 1
            self.failure_counter = 0
        else:
            self.success_counter = 0
            self.failure_counter += 1

        if self.success_counter >= 3:
            self.length = min(self.length * 2.0, self.length_max)
            self.success_counter = 0
        elif self.failure_counter >= 5:
            self.length /= 2.0
            self.failure_counter = 0

        if self.length < self.length_min:
            self.length = 0.1


class TurboAgent:
    def __init__(self, spice_driver):
        self.driver = spice_driver
        self.gatekeeper = Gatekeeper(spice_driver)
        self.train_X = torch.empty(0, PARAM_DIM, dtype=DTYPE, device=DEVICE) #40维参数，空的张量# 创建一个空张量 (0行, 40列)

        self.train_Y = torch.empty(0, 1, dtype=DTYPE, device=DEVICE) #1维空张量
        self.trust_regions = []

        # [SDR 新增] 用于存储 SDR 的硬约束 (归一化空间 [0,1])
        # 默认是全空间 [0.0, 1.0]
        self.sdr_lb = torch.zeros(PARAM_DIM, dtype=DTYPE, device=DEVICE)
        self.sdr_ub = torch.ones(PARAM_DIM, dtype=DTYPE, device=DEVICE)
        self.grad_ema = None

    def init_samples(self):
        """LHS 初始化"""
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
            loss = self.driver.run_multidelity(x, fidelity='high')
            y_list.append(-loss)
            if i % 5 == 0: print(f"    Init {i}/{N_INIT} done.")

        self.train_X = x_tensor
        self.train_Y = torch.tensor(y_list, dtype=DTYPE, device=DEVICE).unsqueeze(-1) #神经网络通常要求输入输出必须是矩阵（二维），哪怕只有一列数据，也要竖着排，不能横着排。
        self._init_trust_regions()

    def _init_trust_regions(self):  #############m - turbo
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
        """[SDR 新增] 外部调用此函数来更新 SDR 搜索范围"""
        self.sdr_lb = lb_norm
        self.sdr_ub = ub_norm
        print(f"🔒 [SDR] 搜索空间已缩减/更新。")

        # =================================================================
        # 🆕 [方案 2] 基于局部梯度的信赖域塑形 (Teacher's Choice)
        # =================================================================

    def calculate_gradient_weights(self, gp_model, tr_center):
        """
        计算 GP 后验均值在当前中心点的梯度，作为敏感度指标。
        逻辑：梯度越大 -> 越敏感 -> 信赖域应该越小 (Weights 越小)
        """
        # 1. 准备求导张量
        # 必须 clone() 并 detach()，因为 tr_center 来自以前的计算图
        # requires_grad_(True) 开启 PyTorch 的自动求导引擎
        # 确保输入有 batch 维度 (1, D)
        x_center = tr_center.clone().detach().to(gp_model.train_inputs[0].device).unsqueeze(0)
        x_center.requires_grad_(True)

        # 2. 前向传播：计算 GP 预测均值
        posterior = gp_model.posterior(x_center)
        mean = posterior.mean  # Shape: (1, 1)

        # 3. 反向传播：求梯度 (dMean / dX)
        # 我们需要知道输入变动一点点，预测值变动多少
        # sum() 是为了把 (1,1) 变成标量以便 backward，数学上等价
        mean.sum().backward()

        # 4. 提取梯度 (即敏感度)
        # 取绝对值，我们只关心变化幅度，不关心方向
        grads = x_center.grad.squeeze().abs()  # Shape: (D,)

        # --- 梯度处理与平滑 ---

        # 处理零梯度 (防止除以零)
        grads = torch.clamp(grads, min=1e-9)

        # 5. EMA 平滑 (避震器) - 必不可少！
        # 梯度往往比 lengthscale 更有噪声，必须平滑
        if not hasattr(self, 'grad_ema') or self.grad_ema is None:
            self.grad_ema = grads
        else:
            # 0.8 历史, 0.2 当前 (可以根据噪声情况调整)
            self.grad_ema = 0.8 * self.grad_ema.to(grads.device) + 0.2 * grads

        # 6. 计算权重 (Weights)
        # 核心逻辑：梯度大(陡峭) -> 步长要小 -> Weight 要小
        # 所以 Weight 应该与 梯度 成反比
        raw_weights = 1.0 / (self.grad_ema + 1e-9)

        # 7. 归一化
        # 让权重的均值为 1.0，保证信赖域总体积不变
        weights = raw_weights / raw_weights.mean()

        # 8. 应用温度系数 (可选，调节各向异性的强烈程度)
        # tau = 1.0 (正常), tau < 1.0 (加剧差异)
        tau = 1.0
        weights = weights.pow(1.0 / tau)
        weights = weights / weights.mean()  # 再次归一化

        # 9. 限幅 (Clamping)
        # 防止某个维度被压得过死 (min=0.05) 或 过于奔放 (max=20.0)
        weights = torch.clamp(weights, min=0.05, max=20.0)

        return weights

    def calculate_anisotropic_weights(self, lengthscales, gp_model, train_x):
        """
        方案 1 改良版：EMA + 敏感度倒数 + 均值归一化 + 不确定性门控
        """
        # 1. 计算敏感度 (Sensitivity)
        # Lengthscale 越小，说明越敏感，Score 越大
        sensitivity = 1.0 / (lengthscales + 1e-6)

        # 2. EMA 平滑 (避震器)
        if not hasattr(self, 'ema_sensitivity'):
            # 如果是第一次运行，直接赋值
            self.ema_sensitivity = sensitivity
        else:
            # 0.8 沿用历史，0.2 听取当前
            self.ema_sensitivity = 0.8 * self.ema_sensitivity + 0.2 * sensitivity

        # 3. 归一化 (关键修正！)
        # 用均值归一化，让权重的平均值为 1.0
        tau = 1.0
        raw_weights = self.ema_sensitivity / self.ema_sensitivity.mean()

        # 应用温度
        weights = raw_weights.pow(1.0 / tau)

        # 再次归一化
        weights = weights / weights.mean()

        # 4. 限幅 (Clamping)
        weights = torch.clamp(weights, min=0.1, max=10.0)

        # 5. 置信度门控 (Confidence Gating)
        # 只有当 gp_model 和 train_x 传入时才计算
        if gp_model is not None and train_x is not None:
            with torch.no_grad():
                posterior = gp_model.posterior(train_x)
                # 计算平均标准差 (不确定性)
                avg_std = posterior.variance.sqrt().mean().item()

            # 如果不确定性很高 (比如 > 0.2)，强行把权重拉回 1.0 (各向同性)
            uncertainty_threshold = 0.2
            if avg_std > uncertainty_threshold:
                # 线性过渡
                alpha = min(1.0, (avg_std - 0.05) / 0.15)
                # 融合：(1-a)*Warping + a*Identity
                weights = (1 - alpha) * weights + alpha * torch.ones_like(weights)
                # print(f"🛡️ [Gating] High Uncertainty ({avg_std:.3f}), damping weights...")

        return weights





    def step(self):
        # 1. 拟合 GP
        # 🕵️‍♂️ [Debug] 检查训练数据的分布
        if len(self.train_X) > 0:
            print(f"📊 [GP Input Check]")
            print(f"   Train_X Range: Min={self.train_X.min().item():.4f}, Max={self.train_X.max().item():.4f}")
            # 如果这里打印出的 Max 不是 1.0 左右，或者 Min 不是 0.0 左右
            # 说明你的归一化逻辑彻底断了！

            # 检查 UA (假设 UA 是第 4 列，index=3)
            print(f"   UA column stats: {self.train_X[:, 3]}")

        if len(self.train_Y) > 0:
            model = create_gp_model(self.train_X, self.train_Y, use_warping=USE_INPUT_WARPING)
        if len(self.train_Y) > 0:
            model = create_gp_model(self.train_X, self.train_Y, use_warping=USE_INPUT_WARPING)
        else:
            return

        candidates = torch.empty(0, PARAM_DIM, dtype=DTYPE, device=DEVICE)

        for tr in self.trust_regions:
            # =================================================================
            # [升级版] 激进的物理感知各向异性扭曲 (Aggressive Anisotropic Warping)
            # =================================================================
            if hasattr(model.covar_module, 'base_kernel') and hasattr(model.covar_module.base_kernel, 'lengthscale'):
                lengthscales = model.covar_module.base_kernel.lengthscale.squeeze().detach().clone()
            else:
                lengthscales = torch.ones(PARAM_DIM, device=DEVICE)

            # [改动点] 增加平方项 (pow 2.0)，让大的更大，小的更小！
            # 这样 Vth0 (ls小) 会被压得更扁，Tox (ls大) 会被拉得更长
            '''
            weights = (lengthscales / lengthscales.mean()).pow(2.0)
            weights = torch.clamp(weights, min=0.1, max=10.0) #加入限幅
            '''
            if model is not None:
                #weights = self.calculate_anisotropic_weights(lengthscales, model, self.train_X)
                weights = self.calculate_gradient_weights(lengthscales, model, self.train_X)
            else:
            # 如果还没有模型 (第一轮)，就用全 1 权重
                weights = torch.ones(self.dim, device=DEVICE)
            # 计算信赖域边界
            tr_lb = tr.center - (tr.length * weights) / 2.0
            tr_ub = tr.center + (tr.length * weights) / 2.0

            # [关键] 必须同时满足：
            # 1. [0, 1] 全局物理边界
            # 2. SDR 设定的“缩圈”边界
            # 3. TR 自己的边界
            # 取交集 (Intersection)
            combined_lb = torch.max(tr_lb, self.sdr_lb)  # 取较大的下限
            combined_ub = torch.min(tr_ub, self.sdr_ub)  # 取较小的上限

            invalid_indices = combined_lb >= combined_ub

            if invalid_indices.any():
                print("⚠️ 发现冲突！TR (准) 想去 SDR (傻) 禁止的区域。")
                print("👉 决定：无视 SDR 的限制，让 TR 自由飞翔！")

                # 【关键修改】发生冲突时，回退使用 TR 的边界，而不是强行用 SDR
                combined_lb[invalid_indices] = tr_lb[invalid_indices]
                combined_ub[invalid_indices] = tr_ub[invalid_indices]

            # 最后的安全钳位 (0~1 物理边界是绝对不能破的)
            combined_lb = torch.clamp(combined_lb, 0.0, 1.0)
            combined_ub = torch.clamp(combined_ub, 0.0, 1.0)
            # =================================================================

            acq = qLogExpectedImprovement(model, best_f=self.train_Y.max())

            # 在受到 SDR 和 Warping 双重约束的区域内采样
            try:
                X_cand, _ = optimize_acqf(
                    acq,
                    bounds=torch.stack([combined_lb, combined_ub]),
                    q=BATCH_SIZE,
                    num_restarts=5,
                    raw_samples=256,  # 增加采样密度
                    options={"batch_limit": 5, "maxiter": 200}
                )
                candidates = torch.cat([candidates, X_cand])  #torch.cat 是 "Concatenate"（拼接）的意思
            except Exception as e:
                # 兜底：如果 bounds 挤压得太厉害导致优化失败，尝试放松
                # print(f"⚠️ Acq Opt failed: {e}, fallback to random.")
                candidates = torch.cat([candidates, torch.rand(BATCH_SIZE, PARAM_DIM, device=DEVICE)])

        # 3. 多保真度筛选
        valid_X = []
        valid_Y = []
        LOW_FI_THRESHOLD = 300.0  # 放宽一点，防止初期全被 kill

        for cand in candidates:
            passed_physics, penalty_val = self.gatekeeper.screen(cand, gp_model=model)
            if not passed_physics:
                valid_X.append(cand) ## 记下这个烂参数
                valid_Y.append(penalty_val) # 给它记一个很差的分（惩罚分）
                continue

            low_fi_result = self.driver.run_multidelity(cand, fidelity='low')
            loss_low = low_fi_result['loss'] if isinstance(low_fi_result, dict) else low_fi_result
            # 从结果中提取 loss 值。有些 driver 返回的是字典 {'loss': 100}，有些直接返回数值。

            if loss_low < LOW_FI_THRESHOLD: # ✅ Pass: 值得花时间！跑全量高保真仿真 (High-Fi)
                loss_high = self.driver.run_multidelity(cand, fidelity='high')
                valid_Y.append(-loss_high)
                print(f"  ✅ Pass: Low={loss_low:.1f} -> High={loss_high:.1f}")
            else:
                penalty_score = -loss_low * 1.1
                valid_Y.append(penalty_score)

            valid_X.append(cand)

        # 4. 更新数据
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