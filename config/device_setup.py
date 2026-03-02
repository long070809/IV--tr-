# -*- coding: utf-8 -*-#完成
"""
[Device Setup] 器件物理参数配置 (模块化提取版)
基于 PPT 提取流程和 .l 文件标称值自动生成。
"""

# =========================================================
# 1. 参数提取模块定义 (按尺寸/效应分组)
# =========================================================

# 格式: "param_name": (Min, Max)
# 范围基于 mn5all.l 标称值 ±50% 设定



PARAM_MODULES = {


    # =====================================================
    # Module 2: Long Channel Base (基准参数 P0)
    # 中心值严格取自 mn5all.l
    # =====================================================
    "cv":{

        'moin': (3.5, 6.5),  # Nom: 5.0
        'acde': (0.28, 0.55),  # Nom: 0.41
        'noff': (1.2, 2.4),  # Nom: 1.83
        'voffcv': (-0.1, -0.04),  # Nom: -0.073
        # 工艺参数允许微调
        'toxe': (1.3e-8, 1.7e-8),  # Nom: 1.48e-8 (from param toxn_n5) [cite: 765, 769]
        'ndep': (8.0e16, 1.2e17),  # Nom: 1.0e17 [cite: 769]
        'ngate': (0.8e20, 1.2e20),  # Nom: 1.0e20 [cite: 769]
        'vth0': (0.3, 0.8),  # Nom: 0.752


    },





    "long": {
        # --- Threshold Voltage [cite: 773-774] ---
        "vth0":    (0.3, 0.8),       # Nom: 0.752
        "k1":      (0.4, 1.1),         # Nom: 0.895
        "k2":      (0.005, 0.015),     # Nom: 0.010
        #"k3":      (1.5, 2.5),         # Nom: 1.987
        #"k3b":     (1.3, 2.0),         # Nom: 1.682 [cite: 774]

        # --- Mobility [cite: 776-777] ---
        "u0":      (0.065, 0.15),     # Nom: 0.046
        "ua":      (-5e-10, -1e-9), # Nom: -5.72e-10
        "ub":      (1.0e-18, 1e-16), # Nom: 3.76e-18
        "uc":      (6.0e-11, 1.1e-9), # Nom: 8.80e-11

        # --- Saturation & Output [cite: 778-780] ---
        #"vsat":    (5.5e4, 7.5e4),     # Nom: 6.578e4 (这是关键!)
        "a0":      (0.4, 1.5),         # Nom: 1.126
        "ags":     (0.12, 0.22),       # Nom: 0.171
        #"b0":      (1.8e-7, 3.2e-7),   # Nom: 2.49e-7
        "keta":    (0.001, 0.01),   # Nom: -0.0118

        # --- Subthreshold [cite: 780-781] ---
        "voff":    (-0.2, -0.05),     # Nom: -0.137
        "nfactor": (0.01, 1.0),         # Nom: 0.889
        #"minv":    (-0.5, -0.3),       # Nom: -0.419
        #"eta0":    (0.06, 0.10),       # Nom: 0.08

        # --- Series Res & Parasitics [cite: 785] ---
        #"rdsw":    (1300.0, 2000.0),   # Nom: 1646.0 (注意你之前的800太低了)
        #"prwg":    (0.4, 0.8),         # Nom: 0.6
    },

    # =====================================================
    # Module 3: Short Channel Scaling (L-term)
    # 修正短沟道效应，中心值取自 lxxx 参数
    # =====================================================

    "short": {
        #dvt0", "dvt1", "lpe0","lpeb","cdsc","cdscb， "rdsw", "lu0", "prwg","prwb","lint" "dsub","eta0","etab""lvsat", "la0", "lags", "drout","pclm"
        #"dvt0":    (0, 10),  # Nom: 13.54 [cite: 775]
        "dvt0":    (0, 2.91),
        "dvt1":    (0.4, 1.2),         # Nom: 0.585 [cite: 775]
        #"dvt2":    (0.01, 0.04),       # Nom: 0.024 [cite: 776] (正值!)
        "lpe0":    (8.0e-8, 1.5e-7),   # Nom: 1.01e-7 [cite: 775]
        "lpeb":    (8.0e-8, 1.5e-6),
        "cdsc":    (0.1e-4, 2.1e-4),   # Nom: 1646.0 (注意你之前的800太低了)
        "lnfactor":  (0.01,0.1),
        #"rdsw": (0, 2000.0),  # Nom: 1646.0 (注意你之前的800
        #"prwg": (0,1),
        "lint": (-1e-8,8e-8),
        "lu0":   (0.001, 0.1),
        "lua":   (0,1e-9),
        "lub":   (0,3e-17),
        "luc":  (0,3e-11),

        "dsub":     (0.1,0.8),
        "eta0":     (0.05,0.1),
        "etab" :    (-0.15,-0.05),



        # Vsat 随 L 衰减 [cite: 778] "lvsat = 3.57681E-3"
        "vsat":    (8e4, 6e5),     # Nom: 6.578e4 (这是关键!)
        #"lvsat":   (1e-3, 10e-3),
        "lags":    (1.0e-7, 8.0e-7),
        "la0":     (-2.0e-6,-5.0e-7) ,# Nom: 0.160
        "drout":   (0.02, 0.08),         # Nom: 0.56
        "rdsw": (0, 2000.0),  # Nom: 1646.0 (注意你之前的800
        #"pdiblc1": (0.2, 0.4),         # Nom: 0.28
        "pclm": (0.001,0.5),  # Nom: 1646.0 (注意你之前的800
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
DEVICE_TYPE = "nmos"

# ================= 4. 几何尺寸定义 =================
GEOMETRIES = {
    "long": {"W": 5e-6, "L": 20e-6, "weight": 2},
    "short": {"W": 5e-6, "L": 0.18e-6, "weight": 3},
    "narrow": {"W": 0.22e-6, "L": 20e-6, "weight": 1.0},
    "small": {"W": 0.22e-6, "L": 0.6e-6, "weight": 1.0},
    "cv_macro": {"W": 1000e-6, "L": 10e-6, "nf": 100, "weight": 2}
}

# ================= 5. 测量文件路径 =================
MEAS_FILES = {
    "long": "5-20data.mea",
    "short": "5-p18data.mea",
    "narrow": "die1_mn50_data_w_0p22_L_20p0_t_25p0.mea",
    "small": "die1_mn50_data_w_0p22_L_0p6_t_25p0.mea",
    "cv_macro": "MX_mn5_cgg_T25_die1.mea"
}
#    "short": "5-p18data.mea",    "long": "5-20data.mea",


EXTRACTION_STAGES_CV = [
    {
        "name": "Stage_1_CV_Extract",
        "description": "提取氧化层厚度和多晶硅耗尽参数",
        "active_params": list(PARAM_MODULES["cv"].keys()), # 自动加载 'moin', 'toxe', 'vth0' 等
        "target_curves": ["cgg"],
        "target_geometry": "cv_macro",
        "loss_mode": "cv_rmse",
        "max_iters": 240,         # CV 曲线比较平滑，80 次通常足够
        "trust_region_scale": 0.2
    }
]

# --- 任务 2: IV 长沟道提取流水线 (你之前的 EXTRACTION_STAGES) ---
# 目标: 确定 Vth, Mobility, Vsat
EXTRACTION_STAGES_IV_LONG = [
    # Step 1: 亚阈值 (修门)
    {
        "name": "Stage_1_Vth_VBS0",
        "description": "利用 Max-Gm 法，精准对齐 Vth",

        # 🚀 唯一主角：vth0
        # 如果 DIBL 严重，可以带上 dvt0，但建议长沟道只动 vth0
        "active_params": ["vth0","nfactor","u0"],

        # 只跑低压线性区 (Vds=0.05)
        "target_curves": ["idvg_low"],

        # 🚀 启用新写的跨导Vth模式
        "loss_mode": "vth_VBS0",

        # 这一步非常快，因为只算一个标量误差
        "max_iters": 160,
        "trust_region_scale": 0.1
    },

    # =========================================================
    # Step 2: 亚阈值与体效应 (Body Effect)
    # =========================================================
    {
        "name": "Stage_1_K1K2",
        "description": "Vth已定，利用 Log 误差优化 Nfactor 和 K1/K2",

        # 🚀 锁定 vth0 (不在列表里)，专门修其他参数
        # 加入 k1, k2 (修体效应), nfactor (修斜率), voff (修拐点)
        "active_params": ["k1", "k2", ],

        # 必须包含不同 Vbs 的曲线
        "target_curves": ["idvg_low"],

        # 使用不含 Vth 惩罚的 Log 模式
        "loss_mode": "log",

        "max_iters": 80,
        "trust_region_scale": 0.1
    },
    {
        "name": "Stage_2_Polish",
        "description": "提取迁移率 U0 和 UA/UB",
        "active_params": ["u0", "ua", "ub", "uc","a0", "ags", "keta" ],
        # 注意: 此时 Stage 1 的参数会被自动锁定(Fixed)
        "target_curves": ["all"],
        "target_geometry": "long",
        "loss_mode": "weighted",
        "max_iters": 400,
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
              "dvt1","lpe0","lnfactor", #""lpeb","dvt0",
        ],
        "target_curves": ["idvg_low"], # 重点看亚阈值区和平移
        "target_geometry": "short",    # ⚠️ 必须切换到短沟道器件 (L=0.6u)
        "loss_mode": "log",            # 亚阈值用 Log
        "max_iters": 160,
        "trust_region_scale": 0.1
        #"shape_weight_scale": 10.0
    },


    {
        "name": "Stage_2_Short_Global_Polish",
        "description": "短沟道参数全局微调",
        # 激活所有短沟道相关参数
        "active_params": [
               "lu0","lint",  "lub", "vsat", "lags", "la0", "lua", "luc"#"drout", #"rdsw", #"pclm" #"lpe0", "lpeb", "cdsc","lua", "luc"，, "dsub", "eta0", "etab"
        ],
        "target_curves": ["all"],
        "target_geometry": "short",
        "loss_mode": "weighted",
        "max_iters": 400,
        "trust_region_scale": 0.1
    },

]
PIPELINES = {
    "cv": EXTRACTION_STAGES_CV,
    #"iv_long": EXTRACTION_STAGES_IV_LONG,
    "iv_short": EXTRACTION_STAGES_IV_SHORT  # 新增

}
