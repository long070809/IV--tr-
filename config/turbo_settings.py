#完成
import torch
from .device_setup import PARAM_NAMES
import torch
import sys
from pathlib import Path
DTYPE = torch.float64

#模型和hspice路径

HSPICE_CMD = r"C:\synopsys\Hspice_P-2019.06-SP1-1\WIN64\hspice.exe" # 修改为你的真实路径
MODEL_CARD_PATH = r"D:\DeskTop\mn5_spice\model_nmos.l" # 修改为你的真实模型路径
#MODEL_CARD_PATH = r"D:\DeskTop\CV-学习资料\turbo1\extraction_results\model_after_Stage_2_Polish.l"# 修改为你的真实模型路径
MODEL_CARD_PATH = r"D:\DeskTop\CV-学习资料\turbo1\extraction_results\11参数长沟道.l"#




sys.path.append(str(Path(__file__).resolve().parent.parent))

# =========================================================
# [核心修复] 必须从 device_setup 导入 PARAM_BOUNDS_DICT
# =========================================================
from config.device_setup import PARAM_NAMES, PARAM_BOUNDS_DICT

# ================= 1. 核心补丁开关 (Patches) =================
USE_LHS_INIT = True          # LHS 初始化 (必须开启，否则无法利用物理边界)
USE_INPUT_WARPING = True     # 输入空间扭曲 (处理非平稳目标函数)
USE_TURBO_M = True           # TuRBO-m 多信赖域机制
USE_GATEKEEPER = True        # 门神筛选 (物理约束拦截)
USE_STAGE_WARMUP = False    #warm-up
USE_ASPA_WARMUP = True
USE_ANN_SURROGATE = False
# ================= 2. 运行参数 =================
N_TRUST_REGIONS = 4         # 信赖域数量 (TuRBO-m 的 m)
BATCH_SIZE = 16               # 并行 Batch 大小
N_INIT = 40                  # 初始采样点数量 (通常是维度的 2~3 倍)
MAX_WORKERS = 16

#$$\text{总轮次 (Total Iterations)} \approx \frac{\text{总预算 (MAX\_EVALS)} - \text{初始点 (N\_INIT)}}{\text{每批数量 (BATCH\_SIZE)}}$$


# ================= 3. 物理参数边界 (自动转换) =================
PARAM_DIM = len(PARAM_NAMES)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.double

# [关键逻辑] 将 device_setup 里的物理字典转换为 Tensor 边界
# 第一行是 Lower Bounds，第二行是 Upper Bounds
_lower_bounds = []
_upper_bounds = []

for name in PARAM_NAMES:
    # 这里就是你报错的地方，现在上面导入了 PARAM_BOUNDS_DICT，就不会报错了
    if name in PARAM_BOUNDS_DICT:
        lb, ub = PARAM_BOUNDS_DICT[name]
        _lower_bounds.append(lb)
        _upper_bounds.append(ub)
    else:
        # 防御性代码：万一名字对不上，默认给个宽范围 (但最好不要发生)
        print(f"⚠️ Warning: Parameter '{name}' not found in bounds dict! Using [0, 1].")
        _lower_bounds.append(0.0)
        _upper_bounds.append(1.0)

PARAM_BOUNDS = torch.tensor([_lower_bounds, _upper_bounds], dtype=DTYPE, device=DEVICE)

# ================= 4. Gatekeeper 筛选阈值 =================
# 当 GP 模型的不确定性 (Sigma) 大于此值时，即使参数看起来很烂，也放行去探索
GATEKEEPER_UNCERTAINTY_TH = 0.5

# 软约束违规时的基础惩罚分 (防止 Loss 变成 NaN)
SOFT_CONSTRAINT_PENALTY = 1000.0

STAGE_THRESHOLDS = {
    1: 10,    # Stage 1 (CV) 目标: 误差 < 5%
    2: 10.0,   # Stage 2 (Long) 目标: 误差 < 10 (IV Loss 包含了 Log+Linear, 数值较大)
    3: 8.0,   # Stage 3 (Short)
    4: 8.0,   # Stage 4 (Narrow)
    5: 8.0,   # Stage 5 (Small)5
    6: 15.0    # Stage 6 (Global)
}



# =========================================================
# 🔬 [消融实验开关]
# =========================================================
# True: 开启 KNN-Local GP (只用 Top-N + Nearest-K 训练，O(1) 复杂度)
# False: 关闭 (使用全量历史数据训练，O(N^3) 复杂度)
USE_KNN_LOCAL_GP = True

# KNN 设置
MAX_GP_SAMPLES = 60      # GP 训练集最大容量
KNN_TOP_BEST = 10        # 保留全局最好的 N 个点
KNN_NEIGHBORS = 50       # 保留离 TR 中心最近的 K 个点

# config/turbo_settings.py 或 device_setup.py

import torch

# 自动检测 GPU
'''
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    print(f"⚡ [Hardware] Using GPU: {torch.cuda.get_device_name(0)}")
else:
    DEVICE = torch.device("cpu")
    print("🐢 [Hardware] GPU not found, using CPU.")

# 确保数据类型是 float64 (Double)，这对 GP 的数值稳定性至关重要
DTYPE = torch.double
'''