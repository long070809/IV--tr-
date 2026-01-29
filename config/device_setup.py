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
    # Module 2: Long Channel Base (基准参数 P0)
    # 中心值严格取自 mn5all.l
    # =====================================================
    'long': {
        # --- Threshold Voltage [cite: 773-774] ---
        'vth0':    (0.01, 0.95),       # Nom: 0.752
        'k1':      (0.4, 1.1),         # Nom: 0.895
        'k2':      (0.005, 0.015),     # Nom: 0.010
        #'k3':      (1.5, 2.5),         # Nom: 1.987
        #'k3b':     (1.3, 2.0),         # Nom: 1.682 [cite: 774]

        # --- Mobility [cite: 776-777] ---
        'u0':      (0.006, 0.075),     # Nom: 0.046
        'ua':      (-7.0e-10, -4.0e-10), # Nom: -5.72e-10
        'ub':      (2.0e-18, 5.0e-18), # Nom: 3.76e-18
        'uc':      (6.0e-11, 1.1e-10), # Nom: 8.80e-11
        
        # --- Saturation & Output [cite: 778-780] ---
        #'vsat':    (5.5e4, 7.5e4),     # Nom: 6.578e4 (这是关键!)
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
        #dvt0", "dvt1", "lpe0","lpeb","cdsc","cdscb， "rdsw", "lu0", "prwg","prwb","lint" "dsub","eta0","etab""lvsat", "la0", "lags", "drout","pclm"
        #'dvt0':    (0, 10),  # Nom: 13.54 [cite: 775]
        'dvt0':    (0, 2.91),
        'dvt1':    (0.01, 0.5),         # Nom: 0.585 [cite: 775]
        #'dvt2':    (0.01, 0.04),       # Nom: 0.024 [cite: 776] (正值!)
        'lpe0':    (8.0e-8, 1.2e-7),   # Nom: 1.01e-7 [cite: 775]
        'lpeb':    (8.0e-8, 1.5e-6),
        'cdsc':    (0.1e-4, 2.1e-4),   # Nom: 1646.0 (注意你之前的800太低了)

        #'rdsw': (0, 2000.0),  # Nom: 1646.0 (注意你之前的800
        #'prwg': (0,1),
        'lint': (10e-9,8e-8),
        #'lu0':   (5.0e-9, 1.2e-8),
        'lua':   (1e-11,9e-11),
        'lub':   (1e-19,8e-19),
        'luc':  (1e-11,5e-11),

        'dsub':     (0.1,0.8),
        'eta0':     (0.05,0.1),
        'etab' :    (-0.15,-0.05),


        
        # Vsat 随 L 衰减 [cite: 778] "lvsat = 3.57681E-3"
        'vsat':    (5.5e4, 3e5),     # Nom: 6.578e4 (这是关键!)
        #'lvsat':   (1e-3, 10e-3),
        'lags':    (1.0e-7, 8.0e-7),
        'la0':     (-5.0e-7, -2.0e-6), # Nom: -3.59e-7 [cite: 779]
        'pclm':    (0.01, 0.20),       # Nom: 0.160
        'drout':   (0.02, 0.08),         # Nom: 0.56
        'rdsw': (0, 2000.0),  # Nom: 1646.0 (注意你之前的800
        #'pdiblc1': (0.2, 0.4),         # Nom: 0.28
    },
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
        "name": "Stage_1_threshold",
        "description": "提取阈值电压 Vth0 和 亚阈值斜率",
        # 显式指定参数，确保物理意义解耦
        "active_params": ["vth0", "k1", "k2","nfactor", "voff"],
        "target_curves": ["idvg_low"],
        "loss_mode": "log",       # 重点！
        "max_iters": 320,
        "trust_region_scale": 0.1,
        "shape_weight_scale": 1.0  # 默认权重
    },


    # Step 3: 线性区 (修路)
    {
        "name": "Stage_2_Linear",
        "description": "提取迁移率 U0 和 UA/UB",
        "active_params": ["u0", "ua", "ub", "uc", ],
        # 注意: 此时 Stage 1 的参数会被自动锁定(Fixed)
        "target_curves": ["idvg_low"],
        "loss_mode": "linear",
        "max_iters": 320,
        "trust_region_scale": 0.1
    },
    # Step 4: 饱和区 (修水管)
    {
        "name": "Stage_3_Saturation",
        "description": "提取饱和速度 Vsat 和 输出电导",
        "active_params": [ "a0", "ags", "keta"],
        "target_curves": ["idvd", "idvg_high"],
        "loss_mode": "linear",
        "max_iters": 320,
        "trust_region_scale": 0.1
    },

]
EXTRACTION_STAGES_IV_SHORT = [
    # Step 1: 亚阈值修正 (Vth Roll-off & DIBL)
    # 短沟道最显著的特征是 Vth 随 L 减小而下降 (Roll-off) 以及 DIBL 效应
    {
        "name": "Stage_1_Short_Subthreshold",
        "description": "提取短沟道 Vth 偏移 (DVT0/1) 和 DIBL 效应",
        # 核心参数:
        # dvt0, dvt1: 控制 Vth 随 L 减小的幅度 (Roll-off)
        # lvth0: Vth 的长度反比修正项
        "active_params": [
              "dvt1"# "lpe0","lpeb","dvt0",
        ],
        "target_curves": ["idvg_low"], # 重点看亚阈值区和平移
        "target_geometry": "short",    # ⚠️ 必须切换到短沟道器件 (L=0.6u)
        "loss_mode": "log",            # 亚阈值用 Log
        "max_iters": 320,
        "trust_region_scale": 0.1
        #"shape_weight_scale": 10.0
    },

    # Step 2: 线性区修正 (RDSW & Mobility Degradation)
    # 短沟道下，沟道电阻变小，源漏寄生电阻 (RDSW) 变得不可忽略
    # 同时迁移率也会随 L 发生变化 (lu0)
    {
        "name": "Stage_2_Short_Linear",
        "description": "提取寄生电阻 RDSW 和 迁移率长度修正 LU0",
        # 核心参数:
        # rdsw: 源漏串联电阻 (对 Id_lin 影响巨大)
        # lu0: 迁移率随 L 的修正
        "active_params": [
             # 在这里填入控制线性电流的参数
              "lua", "lub", "luc","lint"#"prwb",
        ],
        "target_curves": ["idvg_low"], # 线性区大电流
        "target_geometry": "short",
        "loss_mode": "linear",         # 线性区用 Linear
        "max_iters": 240,
        "trust_region_scale": 0.1
    },


########需要增加一步饱和区阈值电压
    {
        "name": "Stage_3_Short_Saturation_threshold",
        "description": "饱和区转移曲线阈值电压",

        "active_params": [
            "dsub","eta0","etab"
        ],
        "target_curves": ["idvg_high"],  # 线性区大电流
        "target_geometry": "short",
        "loss_mode": "log",  # 线性区用 Linear
        "max_iters": 240,
        "trust_region_scale": 0.1
    },

    # Step 4: 饱和区修正 (Velocity Saturation & CLM)
    # 短沟道下电场极强，速度饱和 (Vsat) 行为与长沟道不同，需要 lvsat 修正
    # 沟道长度调制 (CLM) 和 DIBL 对输出电导的影响也更大
    {
        "name": "Stage_4_Short_Saturation",
        "description": "提取短沟道 Vsat 修正 (LVSAT) 和 输出电导 (PCLM)",
        # 核心参数:
        # lvsat: Vsat 的长度修正
        # pclm: 沟道长度调制系数 (影响 IdVd 斜率)
        # pdiblc1: DIBL 对输出电导的影响
        "active_params": [
             "vsat", "la0", "lags", "drout","pclm","rdsw" #"lvsat",
        ],
        "target_curves": ["idvd", "idvg_high"], # 饱和区曲线
        "target_geometry": "short",
        "loss_mode": "linear",
        "max_iters": 240,
        "trust_region_scale": 0.1
    },

    # Step 5: 短沟道全局微调
    {
        "name": "Stage_5_Short_Global_Polish",
        "description": "短沟道参数全局微调",
        # 激活所有短沟道相关参数
        "active_params": list(PARAM_MODULES['short'].keys()),
        "target_curves": ["all"],
        "target_geometry": "short",
        "loss_mode": "weighted",
        "max_iters": 80,
        "trust_region_scale": 0.05
    }
]
PIPELINES = {
    #'cv': EXTRACTION_STAGES_CV,
    'iv_long': EXTRACTION_STAGES_IV_LONG,
    'iv_short': EXTRACTION_STAGES_IV_SHORT  # 新增

}
