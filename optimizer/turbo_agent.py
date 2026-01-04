import torch
import math
from scipy.stats import qmc
from botorch.acquisition import qLogExpectedImprovement
from botorch.optim import optimize_acqf

# 导入配置和模块
from config.turbo_settings import *
from optimizer.surrogate import create_gp_model
from optimizer.gatekeeper import Gatekeeper


class TurboState:
    """信赖域状态管理 (Trust Region State)"""

    def __init__(self, dim, center):
        self.dim = dim
        self.center = center
        # 初始半径 (归一化空间 [0,1])
        self.length = 0.5
        self.length_min = 0.5 ** 7
        self.length_max = 1.6
        self.failure_counter = 0
        self.success_counter = 0
        self.center_y_val = -float("inf")  # 记录该信赖域内的历史最佳值

    def update(self, Y_next):
        """根据是否找到更好的值来 更新信赖域大小"""
        # 如果新一批数据中最大的值，比当前中心点的值好 (加一点余量 1e-3)
        if Y_next.max() > self.center_y_val + 1e-3:
            self.success_counter += 1
            self.failure_counter = 0
        else:
            self.success_counter = 0
            self.failure_counter += 1

        # 膨胀 (Expand) 或 收缩 (Shrink)
        if self.success_counter >= 3:
            self.length = min(self.length * 2.0, self.length_max)
            self.success_counter = 0
        elif self.failure_counter >= 5:  # 连续失败5次缩小
            self.length /= 2.0
            self.failure_counter = 0

        # 重启保护：如果太小了，这里简单重置为 0.5 (软重启)
        if self.length < self.length_min:
            self.length = 0.5


class TurboAgent:
    def __init__(self, spice_driver):
        self.driver = spice_driver
        self.gatekeeper = Gatekeeper(spice_driver)

        # 历史数据存储
        self.train_X = torch.empty(0, PARAM_DIM, dtype=DTYPE, device=DEVICE)
        self.train_Y = torch.empty(0, 1, dtype=DTYPE, device=DEVICE)

        self.trust_regions = []

    def init_samples(self):
        """LHS 初始化采样"""
        if USE_LHS_INIT:
            print(f"🚀 [Init] Running LHS Sampling (n={N_INIT})...")
            sampler = qmc.LatinHypercube(d=PARAM_DIM)
            sample = sampler.random(n=N_INIT)

            # 注意：TuRBO 优化器在 [0, 1] 空间工作。
            # 物理数值转换由 Driver 层的 denormalize 函数处理。
            # 所以这里直接用 0~1 的 tensor 即可。
            x_tensor = torch.tensor(sample, dtype=DTYPE, device=DEVICE)
        else:
            x_tensor = torch.rand(N_INIT, PARAM_DIM, dtype=DTYPE, device=DEVICE)

        # 运行初始的高保真仿真
        print(f"    Running initial simulations ({N_INIT})...")
        y_list = []
        for i, x in enumerate(x_tensor):
            # 跑 High-Fi
            loss = self.driver.run_multidelity(x, fidelity='high')
            y_list.append(-loss)  # BoTorch 是最大化目标，所以取负 Loss
            if i % 5 == 0: print(f"    Init {i}/{N_INIT} done.")

        self.train_X = x_tensor
        self.train_Y = torch.tensor(y_list, dtype=DTYPE, device=DEVICE).unsqueeze(-1)

        self._init_trust_regions()

    def _init_trust_regions(self):
        # 初始化信赖域，中心设为当前历史最佳点
        if len(self.train_Y) == 0: return

        best_idx = self.train_Y.argmax()
        center = self.train_X[best_idx]
        center_y = self.train_Y[best_idx].item()

        self.trust_regions = []
        for _ in range(N_TRUST_REGIONS):
            tr = TurboState(PARAM_DIM, center)
            tr.center_y_val = center_y
            self.trust_regions.append(tr)

    def step(self):
        """执行一步优化 (One Iteration)"""

        # 1. 拟合 GP 模型
        if len(self.train_Y) > 0:
            # use_warping=True 开启 BoTorch 自带的 Input Warping (Kumaraswamy CDF)
            # 这可以和下面的信赖域扭曲叠加使用，效果更好！
            model = create_gp_model(self.train_X, self.train_Y, use_warping=USE_INPUT_WARPING)
        else:
            return

            # 2. 生成候选点 (包含你要求的各向异性扭曲逻辑)
        candidates = torch.empty(0, PARAM_DIM, dtype=DTYPE, device=DEVICE)

        for tr in self.trust_regions:
            # =================================================================
            # [核心创新点] 物理感知各向异性信赖域 (Physics-Aware Anisotropic TR)
            # =================================================================
            # A. 从 GP 模型提取 ARD Lengthscales (代表参数敏感度)
            if hasattr(model.covar_module, 'base_kernel') and hasattr(model.covar_module.base_kernel, 'lengthscale'):
                # lengthscale 越小 -> 越敏感 (Vth) -> 需要更精细搜索
                # lengthscale 越大 -> 越迟钝 (Tox) -> 需要大范围搜索
                lengthscales = model.covar_module.base_kernel.lengthscale.squeeze().detach().clone()
            else:
                # 兜底：如果核函数结构不同，退化为各向同性
                lengthscales = torch.ones(PARAM_DIM, device=DEVICE)

            # B. 计算缩放因子 (Weights)
            # 逻辑：权重 = 长度尺度 / 平均长度尺度
            # 这样做的效果：敏感参数范围变窄，迟钝参数范围变宽
            weights = lengthscales / lengthscales.mean()

            # C. 应用到信赖域边界 (TR Bounds)
            # 原始公式: center +/- length / 2
            # 扭曲公式: center +/- (length * weights) / 2
            tr_lb = torch.clamp(tr.center - (tr.length * weights) / 2.0, 0.0, 1.0)
            tr_ub = torch.clamp(tr.center + (tr.length * weights) / 2.0, 0.0, 1.0)

            # [调试打印] 看看 Vth0 (假设是第0个) 和 Tox (假设是第5个) 的区别
            # print(f"  Debug Warp: W_vth={weights[0]:.2f}, W_tox={weights[5]:.2f}")
            # =================================================================

            # D. 在这个“扭曲的长方体”里优化采集函数
            acq = qLogExpectedImprovement(model, best_f=self.train_Y.max())

            # optimize_acqf 会在这个 bounds 限制的范围内找极值
            X_cand, _ = optimize_acqf(
                acq,
                bounds=torch.stack([tr_lb, tr_ub]),
                q=BATCH_SIZE,
                num_restarts=5,  # 增加重启次数以提高搜索质量
                raw_samples=128,
                options={"batch_limit": 5, "maxiter": 200}
            )
            candidates = torch.cat([candidates, X_cand])

        # 3. 多保真度筛选 (Gatekeeper -> Low-Fi -> High-Fi)
        valid_X = []
        valid_Y = []
        # 根据你目前的 Loss ~300，我们可以把门槛设宽一点，比如 200 或 150
        LOW_FI_THRESHOLD = 200.0

        for cand in candidates:
            # (A) 物理约束检查 Gatekeeper
            passed_physics, penalty_val = self.gatekeeper.screen(cand, gp_model=model)
            if not passed_physics:
                valid_X.append(cand)
                valid_Y.append(penalty_val)
                continue

            # (B) 跑低保真仿真 (Low-Fi)
            # Driver 内部会处理 [0,1] -> 物理值的转换
            low_fi_result = self.driver.run_multidelity(cand, fidelity='low')

            if isinstance(low_fi_result, dict):
                loss_low = low_fi_result['loss']
            else:
                loss_low = low_fi_result

            # (C) 决策逻辑
            if loss_low < LOW_FI_THRESHOLD:
                # ✅ 有前途 -> 跑全量仿真
                loss_high = self.driver.run_multidelity(cand, fidelity='high')
                valid_Y.append(-loss_high)  # 存入负 Loss
                print(f"  ✅ Pass: Low={loss_low:.1f} -> High={loss_high:.1f}")
            else:
                # ❌ 表现差 -> 惩罚并跳过 High-Fi
                # 给一个基于 Low-Fi Loss 的软惩罚，让 GP 知道这里不好，但不要给太死
                penalty_score = -loss_low * 1.2
                valid_Y.append(penalty_score)
                # print(f"  🚫 Block: Low={loss_low:.1f}")

            valid_X.append(cand)

        # 4. 更新数据和信赖域
        if len(valid_X) > 0:
            X_new = torch.stack(valid_X)

            # 处理 Y 列表转 Tensor
            if isinstance(valid_Y, list):
                # 兼容 valid_Y 里混杂了 float 和 tensor 的情况
                Y_vals = [y if torch.is_tensor(y) else torch.tensor(y, device=DEVICE) for y in valid_Y]
                Y_new = torch.stack(Y_vals).view(-1, 1)
            else:
                Y_new = valid_Y.view(-1, 1)

            # 拼接到训练集
            self.train_X = torch.cat([self.train_X, X_new])
            self.train_Y = torch.cat([self.train_Y, Y_new])

            # 更新所有信赖域状态
            for tr in self.trust_regions:
                # 更新计数器 (膨胀/收缩)
                tr.update(Y_new)

                # 如果这一批里有打破历史记录的点，把 TR 中心移过去
                if Y_new.max().item() > tr.center_y_val:
                    best_idx_batch = Y_new.argmax()
                    tr.center = X_new[best_idx_batch]
                    tr.center_y_val = Y_new.max().item()

        print(f"Current Best Loss: {-self.train_Y.max().item():.5f}")