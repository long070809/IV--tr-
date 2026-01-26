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
    
    # =====================================================
    # Module 1: CV (电容参数)
    # =====================================================
    'cv_macro': {
        # 基于 mn5all.l [cite: 788-789]
        'moin':   (3.5, 6.5),          # Nom: 5.0
        'acde':   (0.28, 0.55),        # Nom: 0.41
        'noff':   (1.2, 2.4),          # Nom: 1.83
        'voffcv': (-0.1, -0.04),       # Nom: -0.073
        # 工艺参数允许微调
        'toxe':   (1.3e-8, 1.7e-8),    # Nom: 1.48e-8 (from param toxn_n5) [cite: 765, 769]
        'ndep':   (8.0e16, 1.2e17),    # Nom: 1.0e17 [cite: 769]
        'ngate':  (0.8e20, 1.2e20),    # Nom: 1.0e20 [cite: 769]
        'vth0':    (0.65, 0.85),       # Nom: 0.752
    },

    # =====================================================
    # Module 2: Long Channel Base (基准参数 P0)
    # 中心值严格取自 mn5all.l
    # =====================================================
    'long': {
        # --- Threshold Voltage [cite: 773-774] ---
        'vth0':    (0.55, 0.95),       # Nom: 0.752
        'k1':      (0.7, 1.1),         # Nom: 0.895
        'k2':      (0.005, 0.015),     # Nom: 0.010
        #'k3':      (1.5, 2.5),         # Nom: 1.987
        #'k3b':     (1.3, 2.0),         # Nom: 1.682 [cite: 774]

        # --- Mobility [cite: 776-777] ---
        'u0':      (0.025, 0.075),     # Nom: 0.046
        'ua':      (-7.0e-10, -4.0e-10), # Nom: -5.72e-10
        'ub':      (2.0e-18, 5.0e-18), # Nom: 3.76e-18
        'uc':      (6.0e-11, 1.1e-10), # Nom: 8.80e-11
        
        # --- Saturation & Output [cite: 778-780] ---
        'vsat':    (5.5e4, 7.5e4),     # Nom: 6.578e4 (这是关键!)
        'a0':      (0.8, 1.3),         # Nom: 1.126
        'ags':     (0.12, 0.22),       # Nom: 0.171
        #'b0':      (1.8e-7, 3.2e-7),   # Nom: 2.49e-7
        'keta':    (-0.015, -0.008),   # Nom: -0.0118
        
        # --- Subthreshold [cite: 780-781] ---
        'voff':    (-0.2, -0.05),     # Nom: -0.137
        'nfactor': (0.01, 1.0),         # Nom: 0.889
        #'minv':    (-0.5, -0.3),       # Nom: -0.419
        #'eta0':    (0.06, 0.10),       # Nom: 0.08
        
        # --- Series Res & Parasitics [cite: 785] ---
        #'rdsw':    (1300.0, 2000.0),   # Nom: 1646.0 (注意你之前的800太低了)
        #'prwg':    (0.4, 0.8),         # Nom: 0.6
    },

    # =====================================================
    # Module 3: Short Channel Scaling (L-term)
    # 修正短沟道效应，中心值取自 lxxx 参数
    # =====================================================
    'short': {
        # --- Vth Roll-off Physics ---
        'dvt0':    (10.0, 16.0),       # Nom: 13.54 [cite: 775]
        'dvt1':    (0.4, 0.8),         # Nom: 0.585 [cite: 775]
        #'dvt2':    (0.01, 0.04),       # Nom: 0.024 [cite: 776] (正值!)
        #'lpe0':    (8.0e-8, 1.2e-7),   # Nom: 1.01e-7 [cite: 775]
        'rdsw':    (1300.0, 2000.0),   # Nom: 1646.0 (注意你之前的800太低了)

        # --- Geometry Scaling (Length Dependence) ---
        # 这里的范围是 mn5all.l 提取值的 +/- 50%
        
        # Vsat 随 L 衰减 [cite: 778] "lvsat = 3.57681E-3"
        'lvsat':   (2.0e-3, 5.0e-3),   
        
        # Vth 随 L 偏移 [cite: 773] "lvth0 = 2.146E-8"
        #'lvth0':   (1.0e-8, 3.0e-8),
        
        # Mobility 随 L 变化 [cite: 776] "lu0 = 8.735E-9"
        'lu0':     (5.0e-9, 1.2e-8),   
        
        # Ags 随 L 变化 [cite: 779] "lags = 1.5249E-7"
        'lags':    (1.0e-7, 2.0e-7),
        
        # K2 随 L 变化 [cite: 774] "lk2 = -6.629E-10"
        #'lk2':     (-8.0e-10, -4.0e-10),
        
        # 其他二级参数
        #'la0':     (-5.0e-7, -2.0e-7), # Nom: -3.59e-7 [cite: 779]
        #'lketa':   (-2.0e-8, -0.5e-8), # Nom: -1.29e-8 [cite: 780]
        
        # Output Conductance [cite: 783]
        'pclm':    (0.12, 0.20),       # Nom: 0.160
        'drout':   (0.4, 0.7),         # Nom: 0.56
        'pdiblc1': (0.2, 0.4),         # Nom: 0.28
    },

    # =====================================================
    # Module 4: Narrow Channel Scaling (W-term)
    # 修正窄沟道效应，中心值取自 wxxx 参数
    # =====================================================
    'narrow': {
        # --- Width Dependent Physics ---
        'w0':      (8.0e-8, 1.2e-8),   # Nom: 9.97e-8 [cite: 774]
        'wint':    (-1.8e-7, -1.2e-7), # Nom: -1.54e-7 [cite: 770]
        'dwg':     (-3.0e-8, -2.0e-8), # Nom: -2.58e-8 [cite: 772]
        'dwb':     (-4.0e-8, -2.5e-8), # Nom: -3.18e-8 [cite: 772]

        # --- Geometry Scaling (Width Dependence) ---
        
        # Vsat 随 W 变化 [cite: 778] "wvsat = -0.017"
        'wvsat':   (-0.025, -0.010),
        
        # Vth 随 W 变化 [cite: 773] "wvth0 = -7.826E-9"
        'wvth0':   (-1.0e-8, -5.0e-9),
        
        # Mobility 随 W 变化 [cite: 776] "wu0 = -6.786E-9"
        'wu0':     (-8.0e-9, -5.0e-9),
        
        # K2 随 W 变化 [cite: 774] "wk2 = 0" 
        # (虽然是0，给个小范围允许优化)
        'wk2':     (-1.0e-10, 1.0e-10), 
        
        # K3 随 W 变化 [cite: 774] "wk3 = -1.07E-6"
        #'wk3':     (-1.5e-6, -0.5e-6),
        
        # Ags 随 W 变化 [cite: 779] "wags = 0"
        'wags':    (-1.0e-9, 1.0e-9),
    },

    # =====================================================
    # Module 5: Small Size Scaling (P-term / Area)
    # 修正小尺寸耦合效应，中心值取自 pxxx 参数
    # =====================================================
    'small': {
        # --- Cross Terms [cite: 776] ---
        'dvt0w':   (0.0, 5.0),         # Nom: 0
        'dvt1w':   (4.0e6, 6.5e6),     # Nom: 5.3e6
        'dvt2w':   (-0.04, -0.02),     # Nom: -0.032
        
        # --- Geometry Scaling (Product Dependence) ---
        
        # Vth 随 Area 变化 [cite: 773] "pvth0 = -3.641E-14"
        'pvth0':   (-5.0e-14, -2.0e-14),
        
        # Vsat 随 Area 变化 [cite: 779] "pvsat = -8.022E-9"
        'pvsat':   (-1.2e-8, -5.0e-9),
        
        # Mobility 随 Area 变化 [cite: 777] "pu0 = -3.119E-15"
        'pu0':     (-5.0e-15, -1.0e-15),
        
        # K2 随 Area 变化 [cite: 774] "pk2 = -1.14E-14"
        'pk2':     (-2.0e-14, -0.5e-14),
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


'''
EXTRACTION_STAGES_CV = [
    {
        "name": "Stage_CV_Main",
        "description": "提取氧化层厚度和掺杂浓度",
        # 这里的参数列表直接从 PARAM_MODULES 取，避免手写出错
        "active_params": list(PARAM_MODULES['cv_macro'].keys()),
        "target_curves": ["cgg", "cgd", "cgs"], # 假设你的 driver 能识别这些 key
        "loss_mode": "linear",
        "max_iters": 60, # CV 比较平滑，60次足够
        "trust_region_scale": 0.2 # CV 比较简单，可以胆子大一点
    }
]
'''
# --- 任务 2: IV 长沟道提取流水线 (你之前的 EXTRACTION_STAGES) ---
# 目标: 确定 Vth, Mobility, Vsat
EXTRACTION_STAGES_IV_LONG = [
    # Step 1: 亚阈值 (修门)
    {
        "name": "Stage_1_Subthreshold",
        "description": "提取阈值电压 Vth0 和 亚阈值斜率",
        # 显式指定参数，确保物理意义解耦
        "active_params": ["vth0", "nfactor", "voff", "k1", "k2"],
        "target_curves": ["idvg_low"],
        "loss_mode": "log",       # 重点！
        "max_iters": 160,
        "trust_region_scale": 0.1
    },
    # Step 2: 线性区 (修路)
    {
        "name": "Stage_2_Linear",
        "description": "提取迁移率 U0 和 UA/UB",
        "active_params": ["u0", "ua", "ub", "uc", ],
        # 注意: 此时 Stage 1 的参数会被自动锁定(Fixed)
        "target_curves": ["idvg_low"],
        "loss_mode": "linear",
        "max_iters": 160,
        "trust_region_scale": 0.1
    },
    # Step 3: 饱和区 (修水管)
    {
        "name": "Stage_3_Saturation",
        "description": "提取饱和速度 Vsat 和 输出电导",
        "active_params": ["vsat", "a0", "ags", "keta"],
        "target_curves": ["idvd", "idvg_high"],
        "loss_mode": "linear",
        "max_iters": 160,
        "trust_region_scale": 0.1
    },
    # Step 4: 全局微调 (软系留)
    {
        "name": "Stage_4_Global_Polish",
        "description": "全局微调，消除分步误差",
        "active_params": list(PARAM_MODULES['long'].keys()), # 激活所有长沟道参数
        "target_curves": ["all"],         # 同时看 IdVg 和 IdVd
        "loss_mode": "weighted",          # 综合 Log 和 Linear 误差
        "max_iters": 80,
        "trust_region_scale": 0.05        # ⚠️ 极小半径，防止跑飞
    }
]
PIPELINES = {
    #'cv': EXTRACTION_STAGES_CV,
    'iv_long': EXTRACTION_STAGES_IV_LONG
}
