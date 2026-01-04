
import torch
import math
from scipy.stats import qmc
from botorch.acquisition import qLogExpectedImprovement
from botorch.optim import optimize_acqf

from config.turbo_settings import *
from optimizer.surrogate import create_gp_model
from optimizer.gatekeeper import Gatekeeper

class TurboState:
    """信赖域状态管理"""
    def __init__(self, dim, center):
        self.dim = dim
        self.center = center
        self.length = 0.5 # 初始半径
        self.length_min = 0.5**7
        self.length_max = 1.6
        self.failure_counter = 0
        self.success_counter = 0

    def update(self, Y_next):
        # 简化的 TR 更新逻辑
        if Y_next.max() > self.center_y_val: # 这一轮有更好的
            self.success_counter += 1
            self.failure_counter = 0
        else:
            self.success_counter = 0
            self.failure_counter += 1

        # 膨胀或收缩
        if self.success_counter >= 3:
            self.length = min(self.length * 2.0, self.length_max)
            self.success_counter = 0
        elif self.failure_counter >= 5: # 这里的数字可调
            self.length /= 2.0
            self.failure_counter = 0

        if self.length < self.length_min:
            # 重启逻辑需在 Agent 中实现，这里重置为默认
            self.length = 0.5

class TurboAgent:
    def __init__(self, spice_driver):
        self.driver = spice_driver
        self.gatekeeper = Gatekeeper(spice_driver)

        # 存储历史数据
        self.train_X = torch.empty(0, PARAM_DIM, dtype=DTYPE, device=DEVICE)
        self.train_Y = torch.empty(0, 1, dtype=DTYPE, device=DEVICE)

        self.trust_regions = []

    def init_samples(self):
        """LHS 初始化"""
        if USE_LHS_INIT:
            print(f"🚀 [Init] Running LHS Sampling (n={N_INIT})...")
            sampler = qmc.LatinHypercube(d=PARAM_DIM)
            sample = sampler.random(n=N_INIT)
            lb = PARAM_BOUNDS[0].cpu().numpy()
            ub = PARAM_BOUNDS[1].cpu().numpy()
            x_init = qmc.scale(sample, lb, ub)
            x_tensor = torch.tensor(x_init, dtype=DTYPE, device=DEVICE)
        else:
            x_tensor = torch.rand(N_INIT, PARAM_DIM, dtype=DTYPE, device=DEVICE)
            # Scale to bounds...

        # 跑 High-Fi 收集初始数据
        print(f"    Running initial simulations ({N_INIT})...")
        y_list = []
        for i, x in enumerate(x_tensor):
            loss = self.driver.run_multidelity(x, fidelity='high')
            y_list.append(-loss) # BoTorch Maximize
            if i % 5 == 0: print(f"    Init {i}/{N_INIT} done.")

        self.train_X = x_tensor
        self.train_Y = torch.tensor(y_list, dtype=DTYPE, device=DEVICE).unsqueeze(-1)

        self._init_trust_regions()

    def _init_trust_regions(self):
        # 简单策略：选最好的点作为所有 TR 的初始中心
        best_idx = self.train_Y.argmax()
        center = self.train_X[best_idx]
        center_y = self.train_Y[best_idx]

        self.trust_regions = []
        for _ in range(N_TRUST_REGIONS):
            tr = TurboState(PARAM_DIM, center)
            tr.center_y_val = center_y # 记录中心点的分值用于比较
            self.trust_regions.append(tr)

    def step(self):
        # 1. 拟合 GP 模型
        # 注意：这里假设 create_gp_model 已经在文件头部导入
        if len(self.train_Y) > 0:
            model = create_gp_model(self.train_X, self.train_Y, use_warping=USE_INPUT_WARPING)

        # 2. 生成候选点 (Batch)
        # 这里为了演示简洁，假设已经有了信赖域循环逻辑
        # 实际 TuRBO 通常会对每个 TR 生成一批点。
        # 如果你的代码是单 TR 或者简化版，逻辑如下：

        # --- [注意] 这里你需要保留你原有的 Acquisition Function 代码 ---
        # 下面是一个标准的 TuRBO 生成候选点流程示例
        candidates = torch.empty(0, PARAM_DIM, dtype=DTYPE, device=DEVICE)

        for tr in self.trust_regions:
            # (A) 计算 TR 边界
            weights = model.covar_module.base_kernel.lengthscale.squeeze().detach()
            weights = weights / weights.mean()
            weights = weights / torch.prod(weights.pow(1.0 / len(weights)))
            tr_lb = torch.clamp(tr.center - weights * tr.length / 2.0, 0.0, 1.0)
            tr_ub = torch.clamp(tr.center + weights * tr.length / 2.0, 0.0, 1.0)

            # (B) 采集函数优化
            acq = qLogExpectedImprovement(model, best_f=self.train_Y.max())
            # 这里的 bounds 应该用 tr_lb/tr_ub 限制，或者用全局 bounds
            # 为了代码能跑，这里假设你用的是全局 bounds 加上 tr 限制
            X_cand, _ = optimize_acqf(
                acq,
                bounds=torch.stack([tr_lb, tr_ub]),  # 限制在信赖域内
                q=BATCH_SIZE,
                num_restarts=2,
                raw_samples=64,
                options={"batch_limit": 5, "maxiter": 200}
            )
            candidates = torch.cat([candidates, X_cand])

        # 3. [核心逻辑] 多保真度筛选 (Low-Fi -> High-Fi)
        valid_X = []
        valid_Y = []
        LOW_FI_THRESHOLD = 5.0  # 阈值可调

        for cand in candidates:
            # --- 第一关：Gatekeeper 物理硬约束 ---
            passed_physics, penalty_val = self.gatekeeper.screen(cand, gp_model=model)
            if not passed_physics:
                valid_X.append(cand)
                valid_Y.append(penalty_val)
                continue

            # --- 第二关：Low-Fi 仿真 (Long + CV) ---
            low_fi_result = self.driver.run_multidelity(cand, fidelity='low')

            # 解析 loss
            if isinstance(low_fi_result, dict):
                loss_low = low_fi_result['loss']
            else:
                loss_low = low_fi_result

            # --- 决策时刻 ---
            if loss_low < LOW_FI_THRESHOLD:
                # ✅ Pass -> 跑全局 High-Fi
                loss_high = self.driver.run_multidelity(cand, fidelity='high')
                valid_Y.append(-loss_high)  # BoTorch Maximize
                print(f"  ✅ Pass: Low={loss_low:.3f} -> High={loss_high:.3f}")
            else:
                # ❌ Block -> 惩罚
                penalty_score = -loss_low * 1.5
                valid_Y.append(penalty_score)
                # print(f"  🚫 Block: Low={loss_low:.3f}")

            valid_X.append(cand)

        # 4. 更新数据 (Data Update)
        # [注意] 这几行必须和上面的 for 循环对齐 (顶格缩进 8 空格)
        if len(valid_X) > 0:
            X_new = torch.stack(valid_X)
            Y_new = torch.tensor(valid_Y, dtype=DTYPE, device=DEVICE).unsqueeze(-1)

            self.train_X = torch.cat([self.train_X, X_new])
            self.train_Y = torch.cat([self.train_Y, Y_new])

            # 5. 更新信赖域 (Trust Region Update)
            # [关键] 这段代码必须在 step 函数层级，不能缩进到 if 里面，也不能在 for cand 里面
            # 你的报错就是因为这里缩进不对
            for tr in self.trust_regions:
                # 简单逻辑：如果这一批有比之前更好的，就 Expand，否则 Shrink
                # 注意：TuRBO 标准逻辑是看这一批最好的点是否在 TR 内且更好
                # 这里使用简化逻辑：只看 Batch Max


                tr.update(Y_new)

                # 如果找到了新高，移动中心
                if Y_new.max().item() > tr.center_y_val:
                    best_idx_batch = Y_new.argmax()
                    tr.center = X_new[best_idx_batch]
                    tr.center_y_val = Y_new.max().item()
        print(f"Current Best Loss: {-self.train_Y.max().item():.5f}")

