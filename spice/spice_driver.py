# -*- coding: utf-8 -*-
"""
[Spice Driver] 仿真调度总指挥 (最终物理隔离版)

核心功能：
1. 任务调度：根据 active_tasks 决定跑什么仿真。
2. 物理锚定：在跑基础效应 (CV/Long) 时，强制锁死高阶效应参数 (Short/Narrow)，
   防止 LHS 初始化时的随机噪声干扰 ARD 学习。
3. 智能评分：IV (Hybrid Log+Linear) + CV (NRMSE)。
"""
import numpy as np
import torch
import pandas as pd
from config.device_setup import GEOMETRIES, PARAM_NAMES, PARAM_BOUNDS_DICT
from config.turbo_settings import DEVICE
from spice.spice_runner import run_simulation

# =========================================================
# [配置] 标称值锚点 (Nominal Anchors)
# =========================================================
# 当我们需要屏蔽某些物理效应时，将相关参数强制重置为这些典型值。
# 请根据你的工艺文档 (Process Design Rule) 微调这些值。
PARAM_NOMINALS = {
    # --- 短沟道标称值 (用于 Long/CV 阶段屏蔽 Short 效应) ---
    'dvt0': 13.54, 'dvt1': 0.58, 'dvt2': -0.032,
    'eta0': 0.08, 'etab': -0.07, 'dsub': 0.56,
    'pclm': 1.3, 'pdiblc1': 0.39, 'pdiblc2': 0.0086,
    'rdsw': 1200.0,  # 寄生电阻通常在 Long Channel 也不重要

    # --- 窄沟道标称值 (用于 Long/CV/Short 阶段屏蔽 Narrow 效应) ---
    'k3': 0.0, 'k3b': 0.0, 'w0': 0.0,
    'dwg': 0.0, 'dwb': 0.0,

    # --- 小尺寸标称值 ---
    'dvt0w': 0.0, 'dvt1w': 5.3e6, 'dvt2w': -0.032
}


class SpiceDriver:
    def __init__(self, data_manager):
        self.dm = data_manager

    def _clamp_params_by_config(self, params_dict):
        """[安全卫士] 强制限制参数范围"""
        clamped_params = params_dict.copy()
        for key, val in params_dict.items():
            if key in PARAM_BOUNDS_DICT:
                low, high = PARAM_BOUNDS_DICT[key]
                clamped_params[key] = np.clip(val, low, high)
        return clamped_params

    def _vector_to_dict(self, vector):
        """[解码] 归一化向量 -> 物理参数字典"""
        if torch.is_tensor(vector):
            norm_vals = vector.detach().cpu().numpy().flatten()
        else:
            norm_vals = np.array(vector).flatten()

        lbs, ubs = [], []
        # 必须严格按照 PARAM_NAMES 顺序解包
        for name in PARAM_NAMES:
            l, u = PARAM_BOUNDS_DICT.get(name, (0.0, 1.0))
            lbs.append(l)
            ubs.append(u)

        phys_vals = np.array(lbs) + norm_vals * (np.array(ubs) - np.array(lbs))
        return dict(zip(PARAM_NAMES, phys_vals))

    # =================================================================
    # [核心] 多保真度仿真调度接口
    # =================================================================
    def run_multidelity(self, params_vector, fidelity='high', active_tasks=None):
        """
        :param active_tasks: list, 指定要跑哪些任务 (e.g. ['cv_cgg'] or ['long', 'short'])
        """
        # 1. 参数解码 (此时拿到的是包含 LHS 随机噪声的原始参数)
        raw_params = self._vector_to_dict(params_vector)
        base_params = self._clamp_params_by_config(raw_params)

        # 2. 任务解析
        tasks = []
        if active_tasks:
            tasks = [t for t in active_tasks if t in GEOMETRIES]

        # [兜底] 如果没传 active_tasks，默认跑全量 (Global Stage)
        if not tasks:
            tasks = list(GEOMETRIES.keys())

        # 3. 循环仿真
        total_loss = 0.0
        loss_breakdown = {}
        feature_cache = {}

        for geo_key in tasks:
            geo_config = GEOMETRIES[geo_key].copy()
            geo_config['name'] = geo_key

            # =========================================================
            # [关键逻辑] 物理锚定 (Physics Anchoring)
            # 目的：根据当前任务类型，强制清洗掉不相关的“噪声参数”
            # =========================================================
            sim_params = base_params.copy()

            # 定义噪声组
            short_noise = ['dvt0', 'dvt1', 'dvt2', 'eta0', 'etab', 'dsub', 'pclm', 'pdiblc1', 'pdiblc2', 'rdsw']
            narrow_noise = ['k3', 'k3b', 'w0', 'dwg', 'dwb']
            small_noise = ['dvt0w', 'dvt1w', 'dvt2w']

            keys_to_reset = []

            # --- A. 跑 CV 或 Long Channel ---
            # 此时我们要看 Vth0, Toxe, U0 等核心参数
            # 但绝不想看 Short/Narrow 效应 (防止 LHS 随机值干扰)
            if 'cv' in geo_key.lower() or 'long' in geo_key.lower():
                keys_to_reset = short_noise + narrow_noise + small_noise

            # --- B. 跑 Short Channel ---
            # 保留 Short 参数！保留 Long 参数 (作为基底)！
            # 只清除 Narrow, Small
            elif 'short' in geo_key.lower():
                keys_to_reset = narrow_noise + small_noise

            # --- C. 跑 Narrow Channel ---
            # 保留 Narrow 参数！
            # 清除 Short (通常 Narrow 器件 L 也是大的), Small
            elif 'narrow' in geo_key.lower():
                keys_to_reset = short_noise + small_noise

            # 执行覆盖
            for k in keys_to_reset:
                if k in PARAM_NOMINALS:
                    # 只有当 PARAM_NOMINALS 里定义了标称值才覆盖
                    sim_params[k] = PARAM_NOMINALS[k]

            # =========================================================
            # 4. 执行仿真与算分
            # =========================================================

            # A. 获取测量数据
            meas_df = self.dm.get_data(geo_key)
            if meas_df is None or meas_df.empty:
                loss_breakdown[geo_key] = 1e6
                continue

            # B. 统一列名 (Robust Renaming)
            rename_map = {
                'Ids': 'ID', 'Ids_meas': 'ID', 'id': 'ID',
                'Cgg': 'CGG', 'cgg': 'CGG', 'Y': 'CGG',
                'Vgs': 'VGS', 'vgs': 'VGS', 'X': 'VGS',
                'Vds': 'VDS', 'vds': 'VDS',
                'Vbs': 'VBS', 'vbs': 'VBS'
            }
            meas_df.rename(columns=rename_map, inplace=True)

            # 兼容性补丁：如果没有显式的 ID/CGG 列，尝试用 Y 列
            is_cv = 'cv' in geo_key.lower()
            if is_cv and 'CGG' not in meas_df.columns and 'Y' in meas_df.columns:
                meas_df['CGG'] = meas_df['Y']
            if not is_cv and 'ID' not in meas_df.columns and 'Y' in meas_df.columns:
                meas_df['ID'] = meas_df['Y']

            # C. 运行仿真 (使用净化后的 sim_params)
            sim_df = run_simulation(sim_params, geo_config)

            # D. 计算 Loss
            if sim_df.empty:
                task_loss = 10000.0
            else:
                task_loss = self._calculate_loss(sim_df, meas_df, geo_key)

            loss_breakdown[geo_key] = task_loss

            # 累加 Total (High-Fi 时 Agent 会重算，这里仅作参考)
            weight = geo_config.get('weight', 1.0)
            total_loss += task_loss * weight

            # E. 提取特征 (仅 Low-Fi 且跑了 Long 时)
            if fidelity == 'low' and geo_key == 'long':
                feature_cache = self._extract_features(sim_df)

        # 记录 Total
        loss_breakdown['total'] = total_loss

        # ====================================================
        # [返回值逻辑]
        # ====================================================
        if fidelity == 'low':
            # Low-Fi: 返回结构体，带特征
            if not feature_cache: feature_cache = {'SS': 10.0, 'min_gm': -1.0}
            return {
                'loss': total_loss,
                'features': feature_cache,
                'breakdown': loss_breakdown
            }
        else:
            # High-Fi: 直接返回字典，供 Agent 算 GBS-Loss
            return loss_breakdown

    def _calculate_loss(self, sim_df, meas_df, geo_key):
        """
        [Loss 计算引擎]
        CV: NRMSE
        IV: Hybrid (Log + Linear)
        """
        is_cv = 'cv' in geo_key.lower() or 'CGG' in meas_df.columns
        target_col = 'CGG' if is_cv else 'ID'

        if target_col not in sim_df.columns: return 1e6

        # --- 智能数据对齐 ---
        potential_bias = ['VGS', 'VDS', 'VBS']
        on_keys = [c for c in potential_bias if c in sim_df.columns and c in meas_df.columns]

        if not on_keys:
            # 暴力对齐兜底
            min_len = min(len(sim_df), len(meas_df))
            y_sim = sim_df[target_col].values[:min_len]
            y_meas = meas_df[target_col].values[:min_len]
        else:
            # 精确对齐
            # 显式重命名防止后缀混乱
            meas_aligned = meas_df.copy()
            sim_aligned = sim_df.copy()

            # Round 避免浮点不匹配
            for k in on_keys:
                meas_aligned[k] = meas_aligned[k].round(3)
                sim_aligned[k] = sim_aligned[k].round(3)

            meas_col, sim_col = f"{target_col}_meas", f"{target_col}_sim"
            meas_aligned.rename(columns={target_col: meas_col}, inplace=True)
            sim_aligned.rename(columns={target_col: sim_col}, inplace=True)

            merged = pd.merge(meas_aligned, sim_aligned, on=on_keys, how='inner')

            if merged.empty: return 1e6  # 对齐失败

            y_meas = merged[meas_col].values
            y_sim = merged[sim_col].values

        # --- Loss 公式 ---
        if is_cv:
            # CV: Normalized RMSE
            val_meas = np.abs(y_meas) * 1e12  # pF -> F 缩放
            val_sim = np.abs(y_sim) * 1e12
            meas_range = np.max(val_meas) - np.min(val_meas) + 1e-9
            rmse = np.sqrt(np.mean((val_sim - val_meas) ** 2))
            return (rmse / meas_range) * 100.0
        else:
            # IV: Hybrid Log + Linear
            eps = 1e-18
            It = 1e-6  # 电流阈值
            val_meas = np.abs(y_meas) + eps
            val_sim = np.abs(y_sim) + eps

            # Log Error (Quantity order)
            log_diff = np.log10(val_sim) - np.log10(val_meas)

            # Linear Relative Error (On-current accuracy)
            rel = np.abs(val_sim - val_meas) / np.maximum(val_meas, It)
            rel = np.clip(rel, 0.0, 5.0)  # Clip extreme errors

            # Soft Switch Weighting
            tau = 0.25
            w = 1.0 / (1.0 + np.exp(-(np.log10(val_meas) - np.log10(It)) / tau))

            # Combined per-point loss
            per_point = (1.0 - w) * (log_diff ** 2) + w * (rel ** 2)

            # Scale to ~0-100 range
            return np.sqrt(np.mean(per_point)) * 40.0

    def _extract_features(self, df):
        """[Gatekeeper] 提取 SS 和 min_gm"""
        feats = {'SS': 70.0, 'min_gm': 1e-6}
        try:
            if 'VGS' in df.columns and 'ID' in df.columns:
                df = df.sort_values('VGS')
                id_val = df['ID'].abs().values
                vgs = df['VGS'].values

                # min_gm (check oscillation)
                gm = np.gradient(id_val, vgs)
                feats['min_gm'] = np.min(gm)

                # SS
                sub_mask = (id_val > 1e-10) & (id_val < 1e-7)
                if np.sum(sub_mask) > 3:
                    log_id = np.log10(id_val[sub_mask])
                    sub_vgs = vgs[sub_mask]
                    slope = np.polyfit(sub_vgs, log_id, 1)[0]
                    if slope > 0: feats['SS'] = (1.0 / slope) * 1000.0
        except:
            pass
        return feats