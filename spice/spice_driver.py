# -*- coding: utf-8 -*-
"""
[Spice Driver] 仿真调度总指挥 (逻辑修复版)
修改点：
1. Low-Fidelity 模式下，同时调度 'long' (IV) 和 'cv_macro' (CV)。
2. 实现了物理上的“双重锚定”：既检查 Vth/U0，也检查 Tox。
"""
import numpy as np
import torch
from config.device_setup import GEOMETRIES, PARAM_NAMES
from config.turbo_settings import DEVICE
from spice.spice_runner import run_simulation
import pandas as pd
from config.device_setup import GEOMETRIES, PARAM_NAMES, PARAM_MODULES # <--- 加上这个

class SpiceDriver:
    def __init__(self, data_manager):
        self.dm = data_manager

    def _clamp_params_by_config(self, params_dict):
        """
        [安全卫士] 根据 PARAM_MODULES 强制限制参数范围
        防止 TuRBO 生成的非物理参数搞挂 HSpice
        """
        # 1. 把嵌套的 PARAM_MODULES 拍平，方便查找
        # 结构: {'vth0': (0.3, 0.9), 'tox': (1e-9, 2e-9), ...}
        flat_bounds = {}
        for module_name, params in PARAM_MODULES.items():
            for p_name, (low, high) in params.items():
                flat_bounds[p_name] = (low, high)

        # 2. 遍历当前参数，进行限幅
        clamped_params = params_dict.copy()

        for key, val in params_dict.items():
            if key in flat_bounds:
                low, high = flat_bounds[key]

                # 核心逻辑：np.clip
                # 如果 val < low，强制变成 low；如果 val > high，强制变成 high
                if val < low:
                    # print(f"⚠️ [Clamp] {key} too low: {val:.3g} -> {low:.3g}")
                    clamped_params[key] = low
                elif val > high:
                    # print(f"⚠️ [Clamp] {key} too high: {val:.3g} -> {high:.3g}")
                    clamped_params[key] = high
            else:
                # 如果参数不在字典里 (比如一些不重要的参数)，就保持原样
                # 或者给一个默认的安全范围，防止负数
                if val < 0 and 'voff' not in key:  # voff 可以是负的，tox 不能
                    # 简单的启发式保护
                    pass

        return clamped_params

    def _vector_to_dict(self, vector):
        """
        [关键修复] 将 GP 的归一化向量 [0, 1] 映射回 物理参数范围
        """
        # 1. 提取归一化数值 (0~1)
        if torch.is_tensor(vector):
            norm_vals = vector.detach().cpu().numpy().flatten()
        else:
            norm_vals = np.array(vector).flatten()

        # 2. 准备物理边界 (与 PARAM_NAMES 顺序必须严格一致！)
        # 建议在 __init__ 里缓存这就不用每次都算，但写在这里最安全
        lbs = []
        ubs = []

        # 这里的 PARAM_NAMES 必须是你定义参数名的那个列表
        # 假设 self.config 或者 PARAM_BOUNDS_DICT 能取到范围
        from config.device_setup import PARAM_BOUNDS_DICT

        # 辅助函数：找边界
        def get_bounds(key):
            # 先找扁平的
            if key in PARAM_BOUNDS_DICT:
                val = PARAM_BOUNDS_DICT[key]
                if isinstance(val, (list, tuple)) and len(val) == 2:
                    return val
            # 再找嵌套的 (large, small...)
            for mod_k, mod_v in PARAM_BOUNDS_DICT.items():
                if isinstance(mod_v, dict) and key in mod_v:
                    return mod_v[key]
            # 找不到就默认 0~1 (防止报错)
            return (0.0, 1.0)

        for name in PARAM_NAMES:
            l, u = get_bounds(name)
            lbs.append(l)
            ubs.append(u)

        lbs = np.array(lbs)
        ubs = np.array(ubs)

        # 3. 反归一化 (Denormalization) 核心公式
        # Physical = L + Norm * (U - L)
        phys_vals = lbs + norm_vals * (ubs - lbs)

        # 4. 打包返回
        return dict(zip(PARAM_NAMES, phys_vals))

    '''
    def run_multidelity(self, params_vector, fidelity='high'):
        raw_params = self._vector_to_dict(params_vector)
        base_params = self._clamp_params_by_config(raw_params)

        # 定义任务
        if fidelity == 'low':
            tasks = []
            if 'long' in GEOMETRIES: tasks.append('long')
            if 'cv_macro' in GEOMETRIES: tasks.append('cv_macro')
        else:
            tasks = list(GEOMETRIES.keys())

        total_loss = 0.0
        feature_cache = {}

        for geo_key in tasks:
            # ====================================================
            # [关键修改] 必须把 geo_key (名字) 传给 Runner
            # 否则 Runner 只能看到 W/L，不知道它是 'long' 还是 'short'
            # ====================================================
            geo_config = GEOMETRIES[geo_key].copy()  # 复制一份，别改坏了原配置
            geo_config['name'] = geo_key  # <--- 注入名字!

            meas_df = self.dm.get_data(geo_key)

            if meas_df is None or meas_df.empty:
                if fidelity == 'low': return {'loss': 1e6, 'features': {}}
                return 1e6

                # 调用 Runner
            sim_df = run_simulation(base_params, geo_config)

            if sim_df.empty:
                task_loss = 10000.0
            else:
                task_loss = self._calculate_loss(sim_df, meas_df, geo_key)

            weight = geo_config.get('weight', 1.0)
            total_loss += task_loss * weight

            if fidelity == 'low' and geo_key == 'long':
                feature_cache = self._extract_features(sim_df)

        if fidelity == 'low':
            if not feature_cache: feature_cache = {'SS': 10.0, 'min_gm': -1.0}
            return {'loss': total_loss, 'features': feature_cache}
        else:
            return total_loss
        

        '''

    def run_multidelity(self, params_vector, fidelity='high'):
        # 1. 向量转字典 & 限幅
        raw_params = self._vector_to_dict(params_vector)
        base_params = self._clamp_params_by_config(raw_params)

        # ====================================================
        # [探针 1] 打印当前 TuRBO 正在尝试的参数 (抽样打印)
        # ====================================================
        # 看看 vth0 和 tox 是不是一直在变？还是卡死在边界了？
        print(
            f"\n🔍 [Step Check] Params: Vth0={base_params.get('vth0', 0):.4f}, Toxe={base_params.get('toxe', 0):.3e}, U0={base_params.get('u0', 0):.4f}, UA={base_params.get('ua', 0):.3e}, UB={base_params.get('ub', 0):.3e}")

        # 定义任务
        if fidelity == 'low':
            tasks = []
            if 'long' in GEOMETRIES: tasks.append('long')
            if 'cv_macro' in GEOMETRIES: tasks.append('cv_macro')
        else:
            tasks = list(GEOMETRIES.keys())

        total_loss = 0.0
        loss_breakdown = {}  # 记录分项成绩

        for geo_key in tasks:
            geo_config = GEOMETRIES[geo_key].copy()
            geo_config['name'] = geo_key

            # 1. 获取测量数据
            meas_df = self.dm.get_data(geo_key)
            if meas_df is None or meas_df.empty:
                if fidelity == 'low': return {'loss': 1e6, 'features': {}}
                return 1e6

            # 2. 统一列名
            rename_map = {
                'Ids': 'ID', 'Ids_meas': 'ID', 'id': 'ID',
                'Cgg': 'CGG', 'cgg': 'CGG',
                'Vgs': 'VGS', 'vgs': 'VGS',
                'Vds': 'VDS', 'vds': 'VDS',
                'Vbs': 'VBS', 'vbs': 'VBS',
                'v_scan_p': 'VBS', 'X': 'VGS'
            }
            meas_df.rename(columns=rename_map, inplace=True)

            # 兼容性补丁
            is_cv = 'cv' in geo_key.lower()
            if is_cv and 'CGG' not in meas_df.columns and 'Y' in meas_df.columns: meas_df['CGG'] = meas_df['Y']
            if not is_cv and 'ID' not in meas_df.columns and 'Y' in meas_df.columns: meas_df['ID'] = meas_df['Y']

            # 3. 运行仿真
            sim_df = run_simulation(base_params, geo_config)

            # 4. 计算 Loss
            if sim_df.empty:
                task_loss = 10000.0  # 惩罚
            else:
                task_loss = self._calculate_loss(sim_df, meas_df, geo_key)

            weight = geo_config.get('weight', 1.0)
            weighted_loss = task_loss * weight
            total_loss += weighted_loss

            # [探针 2] 记录这一项的得分
            loss_breakdown[geo_key] = task_loss

            if fidelity == 'low' and geo_key == 'long':
                feature_cache = self._extract_features(sim_df)

        # ====================================================
        # [探针 3] 打印总分细则 (最重要的部分！)
        # ====================================================
        breakdown_str = ", ".join([f"{k}: {v:.2f}" for k, v in loss_breakdown.items()])
        print(f"📊 [Loss Breakdown] Total: {total_loss:.2f} | Details -> {{ {breakdown_str} }}")

        if fidelity == 'low':
            if not feature_cache: feature_cache = {'SS': 10.0, 'min_gm': -1.0}
            return {'loss': total_loss, 'features': feature_cache}
        else:
            return total_loss



    def _verify_data_alignment(self, sim_df, meas_df, geo_key):
        """
        在计算 Loss 前，检查仿真数据和测量数据是否对齐。
        检查项：列名、行数、偏置范围。
        """
        is_cv = 'cv' in geo_key.lower() or 'CGG' in meas_df.columns
        target_col = 'CGG' if is_cv else 'ID'

        # 1. 检查目标列是否存在
        if target_col not in sim_df.columns:
            print(f"❌ [Alignment Error] {geo_key}: 仿真结果缺少 '{target_col}' 列！解析可能失败。")
            return

        # 2. 检查行数是否一致
        # (通常 HSpice 会多输出一些点或者少几个点，不一定完全 strict，但不能差太多)
        len_sim = len(sim_df)
        len_meas = len(meas_df)
        if len_sim != len_meas:
            print(f"⚠️ [Alignment Warning] {geo_key}: 数据点数量不一致!")
            print(f"   Sim: {len_sim} points, Meas: {len_meas} points.")
            # 如果差距过大，可能扫描步长不对
            if abs(len_sim - len_meas) > 50:
                print("   ❗ 差距过大，请检查网表扫描步长 (.dc) 是否与测量文件一致！")

        # 3. 检查偏置电压范围 (VGS/VDS)
        # 我们检查每一列 Bias，看 Min/Max 是否大致吻合
        bias_cols = ['VGS', 'VDS', 'VBS']
        for col in bias_cols:
            if col in sim_df.columns and col in meas_df.columns:
                sim_min, sim_max = sim_df[col].min(), sim_df[col].max()
                meas_min, meas_max = meas_df[col].min(), meas_df[col].max()
                if abs(sim_min - meas_min) > 0.01 or abs(sim_max - meas_max) > 0.01:
                    print(f"⚠️ [Alignment Warning] {geo_key}: {col} 扫描范围不匹配!")
                    print(f"   Sim : [{sim_min:.2f}, {sim_max:.2f}]")
                    print(f"   Meas: [{meas_min:.2f}, {meas_max:.2f}]")

    def _calculate_loss(self, sim_df, meas_df, geo_key):
        """
        [最终修正版] 智能对齐 Loss 计算 (Debug 增强版)
        修改点：
        1. 使用 .rename() 显式修改列名，不再依赖 pd.merge 的 suffixes 参数，防止 KeyError。
        2. 修复了之前代码中 suffix='_m' 但读取 '_meas' 的命名不一致 BUG。
        """
        # --- A. 模式识别 ---
        is_cv = 'cv' in geo_key.lower() or 'CGG' in meas_df.columns
        target_col = 'CGG' if is_cv else 'ID'

        # 基础检查
        if target_col not in sim_df.columns:
            return 1000000.0  # 惩罚：仿真失败

        # --- B. 智能数据对齐 (核心逻辑) ---

        # 1. 确定用于对齐的偏置列
        potential_bias = ['VGS', 'VDS', 'VBS']
        on_keys = [c for c in potential_bias if c in sim_df.columns and c in meas_df.columns]

        if not on_keys:
            print(f"⚠️ [Loss Warning] {geo_key}: 找不到公共偏置列，回退到暴力对齐。")
            min_len = min(len(sim_df), len(meas_df))
            y_sim = sim_df[target_col].values[:min_len]
            y_meas = meas_df[target_col].values[:min_len]
        else:
            # 2. 预处理
            sim_aligned = sim_df.copy()
            meas_aligned = meas_df.copy()

            for key in on_keys:
                sim_aligned[key] = sim_aligned[key].round(3)
                meas_aligned[key] = meas_aligned[key].round(3)

            # ==========================================
            # [修改点 1] 显式重命名 (Explicit Rename)
            # 语法: df.rename(columns={'旧名': '新名'}, inplace=True)
            # 目的: 在合并前就确定好列名，防止 pd.merge 自动后缀搞错名字
            # ==========================================
            meas_col_name = f"{target_col}_meas"  # 例如 ID_meas
            sim_col_name = f"{target_col}_sim"  # 例如 ID_sim

            meas_aligned.rename(columns={target_col: meas_col_name}, inplace=True)
            sim_aligned.rename(columns={target_col: sim_col_name}, inplace=True)

            # ==========================================
            # [修改点 2] 执行内连接
            # 变化: 删除了 suffixes 参数，因为我们已经手动改好名字了
            # ==========================================
            merged = pd.merge(meas_aligned, sim_aligned, on=on_keys, how='inner')

            # [Debug 逻辑保持不变]
            alignment_ratio = len(merged) / len(meas_df) if len(meas_df) > 0 else 0
            if alignment_ratio < 0.9:
                # 注意：这里传进去的 aligned DataFrame 列名已经变了，但 diagnose 函数主要看 bias keys，所以不受影响
                self._diagnose_misalignment(sim_df, meas_df, on_keys)  # 传入原始 df 以便诊断函数能读到原始列名

                if len(merged) == 0:
                    return 100000000.0

            if merged.empty:
                return 100.0

            # ==========================================
            # [修改点 3] 提取数据
            # 变化: 直接使用上面定义好的变量名，绝对不会拼错
            # ==========================================
            y_meas = merged[meas_col_name].values
            y_sim = merged[sim_col_name].values

        # --- C. 计算 Loss (保持不变) ---
        # --- C. 计算 Loss (修改版) ---
        if is_cv:
            # CV 部分保持不变，这部分逻辑是健康的 (NRMSE)
            # 结果通常在 5.0 ~ 50.0 之间
            val_meas = np.abs(y_meas) * 1e12
            val_sim = np.abs(y_sim) * 1e12
            # 防止分母为 0
            meas_range = np.max(val_meas) - np.min(val_meas)
            if meas_range < 1e-9: meas_range = 1e-9

            rmse = np.sqrt(np.mean((val_sim - val_meas) ** 2))
            return (rmse / meas_range) * 100.0

        else:
            # =========================================================
            # [IV 核心修复]
            # 放弃无界的百分比误差，改用 Log 误差 + 归一化误差
            # =========================================================

            # 1. 预处理：防止 log(0) 和 负数
            eps = 1e-18  # 极小值
            val_meas = np.abs(y_meas) + eps
            val_sim = np.abs(y_sim) + eps

            # ---------------------------------------------------------
            # Metric A: RMSLE (对数均方根误差) - 这里的王者
            # ---------------------------------------------------------
            # 物理意义：关注数量级的匹配，而不是数值。
            # 1 个数量级的误差 (比如 1e-9 vs 1e-8) -> log_diff = 1.0
            # 结果范围：通常在 0.05 (极好) 到 2.0 (极差) 之间
            log_diff = np.log10(val_sim) - np.log10(val_meas)
            rmse_log = np.sqrt(np.mean(log_diff ** 2))

            # 将 Log 误差放大，使其数值量级与 CV Loss (0~100) 相当
            # 建议系数: 20.0 ~ 50.0
            # 如果 rmse_log = 1.0 (平均差1个数量级)，得分就是 40 分
            score_log = rmse_log * 40.0

            # ---------------------------------------------------------
            # Metric B: 软限制的相对误差 (Soft-Clipped MAPE)
            # ---------------------------------------------------------
            # 目的：确保线性区 (On-Current) 也能拟合准，但绝不爆炸
            # 逻辑：如果是 1000% 的误差，我只记作 200% (2.0)，不让它变成 1000.0

            # 选取较大的值作为分母，可以天然抑制过大的倍数误差
            # 或者直接硬截断
            rel_diff = np.abs(val_sim - val_meas) / (val_meas + 1e-9)

            # [关键] 截断！任何点的误差最多算 5 倍 (500%)
            # 这样即使 Short Channel 漏电差 100 倍，这里的贡献也被锁死在 5.0
            rel_diff_clipped = np.clip(rel_diff, 0, 5.0)

            # 算出平均百分比误差 (0 ~ 5.0)
            mean_rel_err = np.mean(rel_diff_clipped)

            # 放大系数，使其对齐到 0~100 量级
            # mean_rel_err = 0.1 (10%误差) -> score = 2.0
            score_lin = mean_rel_err * 20.0

            # ---------------------------------------------------------
            # 总分合成
            # ---------------------------------------------------------
            # Log 误差占主导 (70%)，线性误差辅助 (30%)
            # 这样 Short Channel 的巨大漏电只会贡献固定的罚分，不会变成天文数字
            total_loss = score_log + score_lin

            # 如果需要 debug，可以打印看看量级是否平衡
            # print(f"LogScore: {score_log:.2f}, LinScore: {score_lin:.2f}")

            return total_loss




    def _diagnose_misalignment(self, sim_df, meas_df, on_keys):
        """
        [Debug 专用] 深度诊断偏置对齐问题
        打印出具体的差异点，帮助用户修改网表。
        """
        print(f"\n{'!' * 60}")
        print(f"🕵️‍♂️ [Alignment Detective] 偏置对齐失败诊断报告")
        print(f"{'!' * 60}")

        # 1. 构造指纹 (Fingerprint)
        # 将对齐键 (如 VGS, VDS) 拼成字符串 "0.050_1.200"
        def make_fp(df):
            # 务必先 round(3) 避免浮点误报
            return df[on_keys].round(3).apply(
                lambda row: "_".join([f"{row[k]:.3f}" for k in on_keys]), axis=1
            )

        sim_fp = set(make_fp(sim_df))
        meas_fp = set(make_fp(meas_df))

        # 2. 集合运算
        common = sim_fp.intersection(meas_fp)
        missing_in_sim = meas_fp - sim_fp  # 测量有，仿真无 (这是致命的)
        extra_in_sim = sim_fp - meas_fp  # 仿真有，测量无 (这是浪费的)

        # 3. 打印统计
        print(f"📊 统计摘要:")
        print(f"   - 测量总点数: {len(meas_fp)}")
        print(f"   - 仿真总点数: {len(sim_fp)}")
        print(f"   - ✅ 成功对齐: {len(common)}")
        print(f"   - ❌ 仿真缺失: {len(missing_in_sim)} (Loss 无法计算这些点!)")
        print(f"   - ⚠️ 仿真多余: {len(extra_in_sim)} (这些点被丢弃了)")

        # 4. 详细样本分析
        if missing_in_sim:
            print(f"\n❌ [CRITICAL] 仿真漏跑了这些点 (Sample 5):")
            # 排序后打印前5个，方便找规律
            sorted_missing = sorted(list(missing_in_sim))
            for fp in sorted_missing[:5]:
                vals = fp.split('_')
                info = ", ".join([f"{k}={v}" for k, v in zip(on_keys, vals)])
                print(f"   -> {{ {info} }}")
            if len(missing_in_sim) > 5: print("   ... 等")

            # 智能推断原因
            # 检查是不是某个维度的范围不对
            print(f"\n💡 [AI 推断] 可能的原因:")
            for i, key in enumerate(on_keys):
                meas_vals = sorted(meas_df[key].round(3).unique())
                sim_vals = sorted(sim_df[key].round(3).unique())

                # 检查范围
                if min(sim_vals) > min(meas_vals) or max(sim_vals) < max(meas_vals):
                    print(f"   👉 {key} 扫描范围不足!")
                    print(f"      Meas: {min(meas_vals)} ~ {max(meas_vals)}")
                    print(f"      Sim : {min(sim_vals)} ~ {max(sim_vals)}")

                # 检查步长 (通过点数估算)
                elif len(sim_vals) < len(meas_vals):
                    print(f"   👉 {key} 扫描步长太大 (点太稀疏)!")
                    print(f"      Meas points: {len(meas_vals)}, Sim points: {len(sim_vals)}")

        if extra_in_sim:
            print(f"\n⚠️ [INFO] 仿真多跑了这些点 (Sample 3):")
            sorted_extra = sorted(list(extra_in_sim))
            for fp in sorted_extra[:3]:
                vals = fp.split('_')
                info = ", ".join([f"{k}={v}" for k, v in zip(on_keys, vals)])
                print(f"   -> {{ {info} }}")
            print("   (建议缩小 .dc 范围以节省时间)")

        print(f"{'!' * 60}\n")

    def _extract_features(self, df):
        """
        [仅 IV 用] 简单提取 SS 和 min_gm
        """
        feats = {'SS': 70.0, 'min_gm': 1e-6}
        try:
            # 确保按 VGS 排序
            df = df.sort_values('VGS')
            id_val = df['ID'].abs().values
            vgs = df['VGS'].values

            # 计算跨导 Gm = dId/dVgs
            gm = np.gradient(id_val, vgs)
            feats['min_gm'] = np.min(gm)  # 检查震荡

            # 计算 SS (Subthreshold Swing)
            # 找亚阈值区: ID 在 1e-10 到 1e-7 之间
            sub_mask = (id_val > 1e-10) & (id_val < 1e-7)
            if np.sum(sub_mask) > 3:
                # SS = dVgs / d(log10(Id))
                log_id = np.log10(id_val[sub_mask])
                sub_vgs = vgs[sub_mask]
                # 简单线性拟合斜率 k = d(logId)/dVgs
                # SS = 1/k * 1000 (mV/dec)
                slope = np.polyfit(sub_vgs, log_id, 1)[0]
                if slope > 0:
                    feats['SS'] = (1.0 / slope) * 1000.0
        except:
            pass
        return feats