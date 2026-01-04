import os
from pathlib import Path

# =============================================================================
# 1. config/device_setup.py
# [学习重点]: 这里定义了物理世界的“元数据”。算法本身不懂物理，全靠这里告诉它
# =============================================================================
file_device_setup = """
# -*- coding: utf-8 -*-
\"\"\"
【器件物理配置】
这里定义了我们要提取的器件结构、参数列表和测量文件。
\"\"\"

# ================= 1. 器件类型 =================
# 'nmos' 或 'pmos'。
# [作用]: 影响 config/constraints.py 中的物理检查逻辑
# (例如: NMOS 的 Vth 必须 > 0, PMOS 必须 < 0)
DEVICE_TYPE = 'nmos' 

# ================= 2. 参数列表 (Param Map) =================
# [作用]: TuRBO 算法只认识数字向量 (Vector: [0.5, 100, ...])
# 这里定义了 Vector 中每一位对应的 BSIM 参数名 (Dict Key)
# [注意]: 顺序绝对不能乱！必须和你的 Spice 模型卡里的顺序一致。
PARAM_NAMES = [
    'vth0', 'u0', 'tox', 'vsat', 'dvt0', 'dvt1', 'dvt2', 'nlx', # 核心层
    'k1', 'k2', 'ua', 'ub', 'uc', 'rdsw', 'w0', 'prwg',          # 迁移率/电阻
    'pclm', 'pdiblc1', 'pdiblc2', 'drout', 'pscbe1', 'pscbe2',   # 输出电导
    'cdsc', 'cdscb', 'cdscd', 'eta0', 'etab',                    # 亚阈值
    'dwg', 'dwb', 'b0'                                           # 几何修正
]

# ================= 3. 几何尺寸 (Geometries) =================
# [作用]: 
# 1. 'long': 用作多保真度的 Low-Fidelity (低成本) 筛选。
# 2. 其他尺寸: 共同构成 High-Fidelity (高成本) 的 Global Loss。
# [权重 weight]: 
# 长沟道(long)是基石，所以权重给 2.0，意味着如果长沟道拟合不好，Loss 会很大。
GEOMETRIES = {
    'long':   {'W': 10e-6,  'L': 10e-6,  'weight': 2.0},  # [门神] 基石数据
    'short':  {'W': 10e-6,  'L': 0.1e-6, 'weight': 1.5},  # 短沟道效应
    'narrow': {'W': 0.1e-6, 'L': 10e-6,  'weight': 1.0},  # 窄沟道效应
    'small':  {'W': 0.1e-6, 'L': 0.1e-6, 'weight': 1.0}   # 综合效应
}

# ================= 4. 数据文件映射 =================
# 确保 data/files/ 目录下有这些文件
MEAS_FILES = {
    'long':   'idvg_long.xls',
    'short':  'idvg_short.xls',
    'narrow': 'idvg_narrow.xls',
    'small':  'idvg_small.xls'
}
"""

# =============================================================================
# 2. config/turbo_settings.py
# [学习重点]: 这里是算法的“控制台”。所有顶会级别的补丁开关都在这。
# =============================================================================
file_turbo_settings = """
# -*- coding: utf-8 -*-
\"\"\"
【算法超参数配置】
控制 TuRBO 的行为以及开启哪些加速补丁。
\"\"\"
import torch
from .device_setup import PARAM_NAMES

# ================= 1. 核心补丁开关 (Patches) =================
# [补丁1] LHS 初始化: 
# 相比随机初始化，LHS 能保证初始点均匀散布在空间角落，避免“扎堆”。
USE_LHS_INIT = True          

# [补丁2] Input Warping (输入扭曲): 
# 自动学习参数的敏感度 (Log/Linear)。BSIM 参数有的动 1% 电流变 10倍，有的没反应。
# 开启后 GP 模型会自动拉伸敏感参数的坐标轴。
USE_INPUT_WARPING = True     

# [补丁3] TuRBO-m (多信赖域): 
# 同时派 m 支探险队去搜。防止一支队伍掉进局部最优出不来。
USE_TURBO_M = True           

# [补丁4] Gatekeeper (门神): 
# 先跑长沟道筛选，再决定要不要跑全套。这是提速的核心。
USE_GATEKEEPER = True        

# ================= 2. 运行参数 =================
N_TRUST_REGIONS = 4          # m: 派出几支探险队 (建议 4)
BATCH_SIZE = 8               # q: 每次并行跑几个仿真 (建议 = CPU 物理核数)
N_INIT = 64                  # 初始采样多少个点 (建议 2 * 参数维度)
MAX_EVALS = 2000             # 总共允许跑多少次仿真

# ================= 3. 参数边界 (Bounds) =================
PARAM_DIM = len(PARAM_NAMES)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.double

# [经验技巧]: 
# 1. 物理意义明确的参数(Vth, Tox)，尽量给窄范围，利用先验知识约束。
# 2. 纯拟合参数(A_bulk, Pclm)，给宽范围 [0, 1] 让 AI 自己猜。
_bounds_list = []
for name in PARAM_NAMES:
    if 'vth0' in name:
        _bounds_list.append([0.1, 0.9])  # 阈值电压大概在 0.3-0.7 之间
    elif 'tox' in name:
        _bounds_list.append([1e-9, 5e-9]) # 厚度在几纳米级别
    elif 'vsat' in name:
        _bounds_list.append([1e4, 2e5])   # 饱和速度
    else:
        _bounds_list.append([0.0, 1.0])   # 其他归一化参数

# 转为 Tensor 格式: shape [2, 30] -> row0: lower, row1: upper
PARAM_BOUNDS = torch.tensor(_bounds_list, dtype=DTYPE, device=DEVICE).T

# ================= 4. 筛选阈值 =================
# 当 GP 模型的不确定性 (Sigma) 大于此值时，即使参数看起来很烂，也放行去探索
GATEKEEPER_UNCERTAINTY_TH = 0.4  
SOFT_CONSTRAINT_PENALTY = 1000.0 
"""

# =============================================================================
# 3. config/constraints.py
# [学习重点]: 把物理常识变成代码。这是区分“盲目AI”和“物理感知AI”的关键。
# =============================================================================
file_constraints = """
# -*- coding: utf-8 -*-
\"\"\"
【物理约束层】
在这里告诉算法：什么是“不像话”的参数。
\"\"\"
import numpy as np
from .device_setup import DEVICE_TYPE

class PhysicalConstraints:

    @staticmethod
    def check_hard_constraints(params_dict):
        \"\"\"
        [第一层拦截] 硬约束 (Hard Constraints)
        特点: 
          1. 只要算一下数字，耗时 0 秒。
          2. 违反即死刑 (Return False)。
        \"\"\"
        # 1. 符号检查 (Vth 正负)
        if DEVICE_TYPE == 'nmos':
            if params_dict.get('vth0', 0.5) < 0: return False # NMOS Vth 不能为负
        else: # pmos
            if params_dict.get('vth0', -0.5) > 0: return False # PMOS Vth 不能为正

        # 2. 物理极限 (不能小于0的参数)
        if params_dict.get('tox', 1e-9) <= 0: return False
        if params_dict.get('u0', 100) <= 0: return False

        # 3. 饱和速度极限 (不能超过声子散射极限 ~1e7 cm/s)
        if params_dict.get('vsat', 0) > 3e7: return False 

        return True

    @staticmethod
    def calculate_soft_violation(low_fi_features):
        \"\"\"
        [第二层拦截] 软约束 (Soft Constraints)
        特点:
          1. 需要跑完长沟道仿真才能知道。
          2. 返回的是“违规程度”(float)，给 TuRBO 指引方向。
        \"\"\"
        violation = 0.0

        # 检查 1: 亚阈值斜率 SS (Subthreshold Swing)
        # 物理常识: 室温下 SS 理论极限是 60 mV/dec。
        # 如果拟合出 SS=50，说明模型彻底错了（漏电过小）。
        ss_val = low_fi_features.get('SS', 70)
        if ss_val < 59.5:
            # 惩罚 = (60 - 50) * 权重
            violation += (60.0 - ss_val) * 10.0

        # 检查 2: 负跨导 (Negative Gm)
        # 物理常识: 电压升高电流必须升高。如果 Gm < 0，说明发生震荡。
        min_gm = low_fi_features.get('min_gm', 0)
        if min_gm < -1e-9:
            violation += abs(min_gm) * 1e6 # 严重违规，重罚

        return violation
"""

# =============================================================================
# 4. spice/spice_driver.py
# [学习重点]: 整个仿真的“调度中心”。它决定了是跑得快(Low)还是跑得准(High)。
# =============================================================================
file_spice_driver = """
# -*- coding: utf-8 -*-
\"\"\"
【仿真驱动器】
负责调度 spice_runner，并计算 Loss。
\"\"\"
import numpy as np
from config.device_setup import GEOMETRIES, PARAM_NAMES
# 引用你原来的代码
from spice.spice_runner import run_simulation 

class SpiceDriver:
    def __init__(self, data_manager):
        self.dm = data_manager

    def _vector_to_dict(self, vector):
        \"\"\"
        [辅助] 将 Tensor 向量转为 参数字典
        例如: [0.5, 1e-9] -> {'vth0': 0.5, 'tox': 1e-9}
        \"\"\"
        vals = vector.cpu().numpy() if hasattr(vector, 'cpu') else vector
        return dict(zip(PARAM_NAMES, vals))

    def run_multidelity(self, params_vector, fidelity='high'):
        \"\"\"
        >>> 多保真度调度的核心逻辑 <<<
        \"\"\"
        base_params = self._vector_to_dict(params_vector)

        # ---------------- 模式 A: 门神模式 (Low-Fi) ----------------
        if fidelity == 'low':
            # 只仿真长沟道 (long)
            # 目的: 快速检查 SS, Vth, 是否震荡
            geo_key = 'long'
            loss, feats = self._run_single_task(geo_key, base_params)

            # 返回 features 供 constraints.py 计算软约束
            return {'loss': loss, 'features': feats}

        # ---------------- 模式 B: 全局模式 (High-Fi) ----------------
        elif fidelity == 'high':
            total_loss = 0.0

            # 循环跑所有尺寸 (Long + Short + Narrow + Small)
            for geo_key, config in GEOMETRIES.items():
                loss, _ = self._run_single_task(geo_key, base_params)

                # 加权 (长沟道权重 2.0，更重要)
                weight = config.get('weight', 1.0)
                total_loss += loss * weight

            return total_loss

    def _run_single_task(self, geo_key, base_params):
        \"\"\"运行单次仿真\"\"\"
        meas_df = self.dm.get_data(geo_key)
        if meas_df is None: return 10.0, {} # 数据缺失保护

        # 1. 强制覆盖 W, L (因为网表里这俩是变量)
        geo_config = GEOMETRIES[geo_key]
        current_params = base_params.copy()
        current_params['W'] = geo_config['W']
        current_params['L'] = geo_config['L']

        # 2. 调用底层 Spice (你原来的代码)
        sim_df = run_simulation(current_params)

        if sim_df.empty:
            return 100.0, {} # 仿真失败(Crash)惩罚

        # 3. 计算误差 (这里简化写了，你可以换成 Paper 11 的 Id + Gm 误差)
        # 建议使用对数误差防止小电流被淹没: mean((log(sim)-log(meas))^2)
        try:
            # [TODO]: 这里需要你写插值对齐逻辑
            # 简单示例:
            err = np.mean((sim_df['ID'].values - meas_df['ID'].values)**2)

            # 4. 提取特征 (仅用于 Low-Fi 检查)
            feats = {}
            if geo_key == 'long':
                # [TODO]: 这里需要实现真实的特征提取
                feats['SS'] = 70.0 
                feats['min_gm'] = 1e-6

            return err, feats

        except Exception:
            return 100.0, {}
"""

# =============================================================================
# 5. optimizer/gatekeeper.py
# [学习重点]: 这里实现了“三层过滤网”。这是你的核心创新点。
# =============================================================================
file_gatekeeper = """
# -*- coding: utf-8 -*-
\"\"\"
【门神模块】(The Gatekeeper)
负责在仿真前拦截垃圾参数。
\"\"\"
import torch
from config.constraints import PhysicalConstraints
from config.turbo_settings import GATEKEEPER_UNCERTAINTY_TH, SOFT_CONSTRAINT_PENALTY

class Gatekeeper:
    def __init__(self, spice_driver):
        self.driver = spice_driver

    def screen(self, candidate_vec, gp_model=None):
        \"\"\"
        筛选逻辑主入口
        返回: (是否通过, 惩罚分值)
        \"\"\"

        # --- 第一层: 硬约束 (Hard Constraints) ---
        # 耗时: 0s
        p_dict = self.driver._vector_to_dict(candidate_vec)
        if not PhysicalConstraints.check_hard_constraints(p_dict):
            # 比如 Vth < 0，直接拒，给极大惩罚
            return False, 1e6 

        # --- 第二层: 长沟道仿真 (Low-Fidelity) ---
        # 耗时: 0.1s
        result = self.driver.run_multidelity(candidate_vec, fidelity='low')

        # 计算软违规程度 (比如 SS 差了多少)
        soft_violation = PhysicalConstraints.calculate_soft_violation(result['features'])

        # 如果完全合规 (violation <= 0)，直接放行
        if soft_violation <= 0:
            return True, 0.0

        # --- 第三层: 不确定性救援 (Active Learning) ---
        # 耗时: 0.01s (GPU 推理)
        # 如果虽然参数违规了，但是 GP 模型对这块区域“一无所知”，
        # 那我们也要放行，去把这个“坑”踩实，防止模型下次还往这猜。
        if gp_model is not None:
            with torch.no_grad():
                # 预测方差 (Sigma)
                posterior = gp_model.posterior(candidate_vec.unsqueeze(0))
                sigma = posterior.variance.sqrt().item()

            if sigma > GATEKEEPER_UNCERTAINTY_TH:
                print(f"⚠️ [救援] 发现未知领域 (Sigma={sigma:.2f})，破格放行！")
                return True, 0.0 

        # 如果确信违规 (Sigma 很小) 且 确实违规 (Violation > 0)
        # 那么这就是垃圾，拦截！
        # 惩罚值包含: 基础惩罚 + 违规程度 * 权重 + 仿真Loss
        penalty = SOFT_CONSTRAINT_PENALTY + soft_violation * 10.0 + result['loss']
        return False, penalty
"""

# =============================================================================
# 6. optimizer/turbo_agent.py
# [学习重点]: TuRBO 的大脑。包含了状态机(State Machine)和信赖域维护。
# =============================================================================
file_turbo_agent = """
# -*- coding: utf-8 -*-
\"\"\"
【TuRBO 智能体】
管理多个信赖域(Trust Regions)的状态，调度 GP 训练和采集。
\"\"\"
import torch
from scipy.stats import qmc
from botorch.acquisition import qLogExpectedImprovement
from botorch.optim import optimize_acqf

from config.turbo_settings import *
from optimizer.surrogate import create_gp_model
from optimizer.gatekeeper import Gatekeeper

class TurboState:
    \"\"\"
    信赖域状态机
    \"\"\"
    def __init__(self, dim, center):
        self.center = center # 信赖域中心点
        self.length = 0.5    # 信赖域半径 (会动态变大变小)

        # 成功/失败 计数器
        self.failure_counter = 0
        self.success_counter = 0

        # 记录该信赖域已知的最好结果
        self.best_value = -float("inf") 

    def update(self, Y_next_max):
        \"\"\"根据这一轮跑出的结果，决定信赖域是扩大还是缩小\"\"\"
        if Y_next_max > self.best_value + 1e-3: 
            # 成功: 找到了更好的点 -> 奖励
            self.success_counter += 1
            self.failure_counter = 0
            self.best_value = Y_next_max
        else:
            # 失败: 没找到 -> 惩罚
            self.success_counter = 0
            self.failure_counter += 1

        # 连续成功 -> 扩大搜索范围 (乘2)
        if self.success_counter >= 3:
            self.length = min(self.length * 2.0, 1.6)
            self.success_counter = 0

        # 连续失败 -> 缩小搜索范围 (除2)
        elif self.failure_counter >= 5:
            self.length /= 2.0
            self.failure_counter = 0

        # 如果缩得太小，通常需要重启 (这里省略重启逻辑)

class TurboAgent:
    def __init__(self, spice_driver):
        self.driver = spice_driver
        self.gatekeeper = Gatekeeper(spice_driver)
        self.train_X = torch.empty(0, PARAM_DIM, dtype=DTYPE, device=DEVICE)
        self.train_Y = torch.empty(0, 1, dtype=DTYPE, device=DEVICE)
        self.trust_regions = [] # 存放 m 个探险队

    def init_samples(self):
        \"\"\"
        [初始化] 补丁: LHS 采样
        \"\"\"
        if USE_LHS_INIT:
            print(f"🚀 [初始化] 正使用 LHS 采样 {N_INIT} 个点...")
            sampler = qmc.LatinHypercube(d=PARAM_DIM)
            sample = sampler.random(n=N_INIT)
            # 映射到物理 Bounds
            lb = PARAM_BOUNDS[0].cpu().numpy()
            ub = PARAM_BOUNDS[1].cpu().numpy()
            x_init = qmc.scale(sample, lb, ub)
            x_tensor = torch.tensor(x_init, dtype=DTYPE, device=DEVICE)
        else:
            # 备用: 随机采样
            x_tensor = torch.rand(N_INIT, PARAM_DIM, dtype=DTYPE, device=DEVICE)

        # 跑一遍 High-Fi 获取初始数据
        print(f"    正在评估初始点...")
        y_list = []
        for x in x_tensor:
            # BoTorch 是求最大值，所以 Loss 取负
            loss = self.driver.run_multidelity(x, fidelity='high')
            y_list.append(-loss) 

        self.train_X = x_tensor
        self.train_Y = torch.tensor(y_list, dtype=DTYPE, device=DEVICE).unsqueeze(-1)

        # 初始化 m 个信赖域
        self._init_trust_regions()

    def _init_trust_regions(self):
        # 简单策略: 大家都从目前最好的点出发，向不同方向探索
        best_idx = self.train_Y.argmax()
        center = self.train_X[best_idx]

        self.trust_regions = []
        for _ in range(N_TRUST_REGIONS):
            tr = TurboState(PARAM_DIM, center)
            tr.best_value = self.train_Y.max().item()
            self.trust_regions.append(tr)

    def step(self):
        \"\"\"TuRBO 迭代主循环\"\"\"

        # 1. 训练代理模型 (GP)
        # 如果开启了 USE_INPUT_WARPING，这里会自动处理
        model = create_gp_model(self.train_X, self.train_Y, use_warping=USE_INPUT_WARPING)

        # 2. 每个探险队(TR) 生成一批候选点
        for tr in self.trust_regions:

            # 使用 qLogEI 采集函数 (支持 Batch 并行)
            acq = qLogExpectedImprovement(model, best_f=self.train_Y.max())

            # 优化采集函数，找到最有希望的点
            # bounds 应该限制在 tr.center +/- tr.length 范围内 (代码简化为全局)
            candidates, _ = optimize_acqf(
                acq, 
                bounds=PARAM_BOUNDS, 
                q=BATCH_SIZE, # 并行生成 q 个点
                num_restarts=3, 
                raw_samples=64
            )

            # 3. 门神筛选 (Gatekeeper)
            valid_X = []
            valid_Y = []

            for cand in candidates:
                # 这一步决定是跑 High-Fi 还是直接拒掉
                passed, penalty = self.gatekeeper.screen(cand, gp_model=model)

                if passed:
                    loss = self.driver.run_multidelity(cand, fidelity='high')
                    valid_Y.append(-loss)
                else:
                    valid_Y.append(-penalty) # 用虚拟惩罚值填充
                valid_X.append(cand)

            # 更新数据
            X_new = torch.stack(valid_X)
            Y_new = torch.tensor(valid_Y, device=DEVICE).unsqueeze(-1)

            self.train_X = torch.cat([self.train_X, X_new])
            self.train_Y = torch.cat([self.train_Y, Y_new])

            # 4. 更新信赖域 (根据这次探索是否成功)
            tr.update(Y_new.max().item())

            # 如果这批点里有更好的，把信赖域中心挪过去
            if Y_new.max() > tr.best_value:
                best_idx_batch = Y_new.argmax()
                tr.center = X_new[best_idx_batch]

        print(f"当前最佳 Loss: {-self.train_Y.max().item():.5f}")
"""

# =============================================================================
# 7. optimizer/surrogate.py & data/data_manager.py & main.py
# (这几个文件逻辑较简单，直接生成)
# =============================================================================
file_surrogate = """
import torch
from botorch.models import SingleTaskGP
from botorch.models.transforms import InputWarping, Standardize
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.fit import fit_gpytorch_mll

def create_gp_model(train_X, train_Y, use_warping=True):
    # [补丁] Input Warping: 自动把 Log 敏感的参数拉伸
    input_tf = InputWarping(train_X.shape[-1]) if use_warping else None

    # Outcome Standardize: 把 Y 值归一化，利于 GP 训练
    outcome_tf = Standardize(m=1)

    model = SingleTaskGP(train_X, train_Y, input_transform=input_tf, outcome_transform=outcome_tf)
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    return model
"""

file_data_manager = """
from pathlib import Path
from config.device_setup import MEAS_FILES
from data.meas_loader import load_measurement_data 

class DataManager:
    def __init__(self):
        self.datasets = {}

    def load_all_data(self):
        print(">>> [Data] 正在加载 4 个尺寸的测量数据...")
        for key, filename in MEAS_FILES.items():
            path = Path(f"./data/files/{filename}")
            if path.exists():
                self.datasets[key] = load_measurement_data(str(path))
                print(f"    ✅ [{key}] 已加载")
            else:
                print(f"    ❌ [{key}] 未找到文件: {path}")

    def get_data(self, key):
        return self.datasets.get(key)
"""

file_main = """
from config.turbo_settings import *
from data.data_manager import DataManager
from spice.spice_driver import SpiceDriver
from optimizer.turbo_agent import TurboAgent

def main():
    print("==========================================")
    print("   TuRBO-m 半导体参数提取系统 (教学版)")
    print("==========================================")

    # 1. 准备数据
    dm = DataManager()
    dm.load_all_data()

    # 2. 组装组件
    driver = SpiceDriver(dm)
    agent = TurboAgent(driver)

    # 3. 初始化 (LHS)
    agent.init_samples()

    # 4. 开始迭代
    print("\\n>>> 开始优化循环...")
    # 计算总共有多少轮 (总次数 / (探险队数 * 每队并行数))
    total_iters = MAX_EVALS // (N_TRUST_REGIONS * BATCH_SIZE)

    for i in range(total_iters):
        print(f"\\n--- Iteration {i+1}/{total_iters} ---")
        agent.step()

if __name__ == "__main__":
    main()
"""

# =============================================================================
# 执行生成逻辑
# =============================================================================
structure = {
    ".": {"main.py": file_main},
    "config": {
        "__init__.py": "",
        "turbo_settings.py": file_turbo_settings,
        "device_setup.py": file_device_setup,
        "constraints.py": file_constraints
    },
    "data": {
        "__init__.py": "",
        "data_manager.py": file_data_manager
    },
    "spice": {
        "__init__.py": "",
        "spice_driver.py": file_spice_driver
    },
    "optimizer": {
        "__init__.py": "",
        "turbo_agent.py": file_turbo_agent,
        "surrogate.py": file_surrogate,
        "gatekeeper.py": file_gatekeeper
    }
}


def create_project_edu():
    base_path = Path.cwd()
    print(f"正在生成教学版工程: {base_path}\\n")

    for folder, contents in structure.items():
        target_dir = base_path / folder
        if folder != ".":
            target_dir.mkdir(parents=True, exist_ok=True)

        for fname, fcontent in contents.items():
            fpath = target_dir / fname
            with open(fpath, "w", encoding="utf-8") as f:
                f.write(fcontent)
            print(f"✅ Created: {folder}/{fname}")

    print("\\n[学习建议]")
    print("1. 先看 config/device_setup.py 理解物理对象。")
    print("2. 再看 optimizer/gatekeeper.py 理解三层过滤逻辑。")
    print("3. 最后看 optimizer/turbo_agent.py 理解算法循环。")


if __name__ == "__main__":
    create_project_edu()