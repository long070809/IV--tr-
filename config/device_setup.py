# -*- coding: utf-8 -*-
"""
[Device Setup] 器件物理参数配置 (模块化提取版)
基于 PPT 提取流程和 .l 文件标称值自动生成。
"""

# =========================================================
# 1. 参数提取模块定义 (按尺寸/效应分组)
# =========================================================
# 格式: 'param_name': (Min, Max)
# 范围基于 mn5all.l 标称值 ±50% 设定

PARAM_MODULES = {
    # -----------------------------------------------------
    # Module 1: Large Size (长沟道 & 大尺寸)
    # 基础 Vth, 迁移率, 输出特性, CV 参数
    # -----------------------------------------------------
    'cv_macro': {
        # --- 核心形状控制 ---
        # moin: Coefficient for gate-bias dependent surface potential
        # Nom: 5.0
        'moin': (2.5, 7.5),
        'acde': (0.2, 0.8),
        'noff': (0.9, 2.7),
        'voffcv': (-0.15, 0.0),
        'toxe': (7.4e-09, 2.22e-08),  # Nom: 1.48e-8
        'ndep': (5.0e16, 1.5e17),  # Nom: 1.0e17
        'ngate': (5.0e19, 1.5e20),  # Nom: 1.0e20
        # [修改建议] vth0 已在 'large' 中定义，这里注释掉以避免覆盖冲突
        # 如果你希望在 CV 阶段也修 vth0，可以在 Agent 代码里单独处理
        'vth0': (0.376, 1.128),
    },

    'long': {
        # --- DC Vth ---
        'vth0': (0.376, 1.128),  # Nom: 0.752
        'k1': (0.448, 1.343),  # Nom: 0.895
        'k2': (0.005, 0.015),  # Nom: 0.010

        # --- DC Mobility (Linear) ---
        'u0': (0.023, 0.069),  # Nom: 0.046
        'ua': (-8.6e-10, -2.8e-10),  # Nom: -5.7e-10
        'ub': (1.8e-18, 5.6e-18),  # Nom: 3.7e-18
        'uc': (4.4e-11, 1.3e-10),  # Nom: 8.8e-11
        'voff': (-0.20, -0.06),  # Nom: -0.137
        'nfactor': (0.44, 1.33),  # Nom: 0.889

        # --- DC Output/Sat ---
        'vsat': (32890.0, 98670.0),  # Nom: 65780
        'a0': (0.56, 1.69),  # Nom: 1.126
        'ags': (0.085, 0.256),  # Nom: 0.171
    },

    # -----------------------------------------------------
    # Module 2: Short Channel (短沟道效应)
    # Vth Roll-off, DIBL, Subthreshold, Series Res
    # -----------------------------------------------------
    'short': {
        # --- Vth Roll-off ---
        'dvt0': (6.77, 20.32),  # Nom: 13.54
        'dvt1': (0.29, 0.88),  # Nom: 0.585
        'lpe0': (5.0e-8, 1.5e-7),  # Nom: 1.01e-7

        # --- Mobility / Series Res ---
        'lint': (3.4e-8, 1.0e-7),  # Nom: 6.79e-8
        'rdsw': (823.0, 2469.0),  # Nom: 1646.0
        'prwg': (0.30, 0.90),  # Nom: 0.60
        'prwb': (-0.2, 0.2),  # Nom: 0.0 (Default Range)

        # --- Subthreshold / DIBL ---
        'dsub': (0.28, 0.84),  # Nom: 0.56
        'eta0': (0.04, 0.12),  # Nom: 0.08

        # --- Output / Sat ---
        'pclm': (0.08, 0.24),  # Nom: 0.16
        'drout': (0.28, 0.84),  # Nom: 0.56
        'pdiblc1': (0.14, 0.42),  # Nom: 0.28
    },

    # -----------------------------------------------------
    # Module 3: Narrow Channel (窄沟道效应)
    # Width dependent Vth & Mobility
    # -----------------------------------------------------
    'narrow': {
        'k3': (0.99, 2.98),  # Nom: 1.98
        'k3b': (0.84, 2.52),  # Nom: 1.68
        'w0': (5.0e-8, 1.5e-7),  # Nom: 9.97e-8
        'wint': (-2.3e-7, -7.7e-8),  # Nom: -1.55e-7
        'dwg': (-3.9e-8, -1.3e-8),  # Nom: -2.59e-8
        'dwb': (-4.8e-8, -1.6e-8),  # Nom: -3.19e-8
        'b0': (1.2e-7, 3.7e-7),  # Nom: 2.49e-7
        'b1': (0.0, 1.0e-6),  # Nom: 0.0 (Default Range)
    },

    # -----------------------------------------------------
    # Module 4: Small Size (小尺寸效应)
    # Cross-term effects
    # -----------------------------------------------------
    'small': {
        'dvt0w': (0.0, 10.0),  # Nom: 0.0 (Default Range)
        'dvt1w': (2.6e6, 8.0e6),  # Nom: 5.3e6
        'dvt2w': (-0.048, -0.016),  # Nom: -0.032
    }
}

# =========================================================
# 2. 辅助工具：扁平化参数列表 (供 TuRBO 使用)
# =========================================================
PARAM_BOUNDS_DICT = {}
for module in PARAM_MODULES.values():
    PARAM_BOUNDS_DICT.update(module)

PARAM_NAMES = list(PARAM_BOUNDS_DICT.keys())

# ================= 3. 器件类型 =================
DEVICE_TYPE = 'nmos'

# ================= 4. 几何尺寸定义 =================
GEOMETRIES = {
    'long': {'W': 20e-6, 'L': 20e-6, 'weight': 2},
    'short': {'W': 20e-6, 'L': 0.6e-6, 'weight': 1.5},
    'narrow': {'W': 0.22e-6, 'L': 20e-6, 'weight': 1.0},
    'small': {'W': 0.22e-6, 'L': 0.6e-6, 'weight': 1.0},
    'cv_macro': {'W': 1000e-6, 'L': 10e-6, 'nf': 100, 'weight': 2}
}

# ================= 5. 测量文件路径 =================
MEAS_FILES = {
    'long': 'die1_mn50_data_w_20p0_L_20p0_t_25p0.mea',
    'short': 'die1_mn50_data_w_20p0_L_0p6_t_25p0.mea',
    'narrow': 'die1_mn50_data_w_0p22_L_20p0_t_25p0.mea',
    'small': 'die1_mn50_data_w_0p22_L_0p6_t_25p0.mea',
    'cv_macro': 'MX_mn5_cgg_T25_die1.mea'
}

# ================= 6. 阶段里程碑 =================
# [Fix] 增加了逗号，防止 SyntaxError
'''
STAGE_MILESTONES = {
    1: 30,    # 0-30轮: 修CV
    2: 60,    # 31-60轮: 专注修地基 (长沟道)
    3: 90,    # 61-90轮: 专注修墙面 (短沟道)
    4: 120,   # 91-120轮: 专注窄沟道
    5: 150,   # 121-150轮: 专注小尺寸
    6: 300    # 151+轮: 全局
}
'''
STAGE_THRESHOLDS = {
    1: 5.0,    # Stage 1 (CV) 目标: 误差 < 5%
    2: 10.0,   # Stage 2 (Long) 目标: 误差 < 10 (IV Loss 包含了 Log+Linear, 数值较大)
    3: 15.0,   # Stage 3 (Short)
    4: 15.0,   # Stage 4 (Narrow)
    5: 20.0,   # Stage 5 (Small)
    6: 15.0    # Stage 6 (Global)
}

# [修改] 阶段强制切换红线 (Hard Stop)
# 原来的 STAGE_MILESTONES 现在的含义变成：
# "如果到了这个轮次还没达标，也强制踢到下一关"
STAGE_MAX_ITERS = {
    1: 50,    # 稍微放宽一点上限
    2: 100,
    3: 150,
    4: 200,
    5: 250,
    6: 500
}