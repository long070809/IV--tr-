# -*- coding: utf-8 -*-
import numpy as np
import torch
import pandas as pd
from config.device_setup import GEOMETRIES, PARAM_NAMES, PARAM_BOUNDS_DICT
from config.turbo_settings import DEVICE
from spice.spice_runner import run_simulation

# [配置] 标称值锚点
PARAM_NOMINALS = {
    'dvt0': 13.54, 'dvt1': 0.58, 'dvt2': -0.032,
    'eta0': 0.08, 'etab': -0.07, 'dsub': 0.56,
    'pclm': 1.3, 'pdiblc1': 0.39, 'pdiblc2': 0.0086,
    'rdsw': 1200.0,
    'k3': 0.0, 'k3b': 0.0, 'w0': 0.0,
    'dwg': 0.0, 'dwb': 0.0,
    'dvt0w': 0.0, 'dvt1w': 5.3e6, 'dvt2w': -0.032
}


class SpiceDriver:
    def __init__(self, data_manager):
        self.dm = data_manager

    def _clamp_params_by_config(self, params_dict):
        clamped_params = params_dict.copy()
        for key, val in params_dict.items():
            if key in PARAM_BOUNDS_DICT:
                low, high = PARAM_BOUNDS_DICT[key]
                clamped_params[key] = np.clip(val, low, high)
        return clamped_params

    def _vector_to_dict(self, vector):
        if torch.is_tensor(vector):
            norm_vals = vector.detach().cpu().numpy().flatten()
        else:
            norm_vals = np.array(vector).flatten()

        lbs, ubs = [], []
        for name in PARAM_NAMES:
            l, u = PARAM_BOUNDS_DICT.get(name, (0.0, 1.0))
            lbs.append(l)
            ubs.append(u)

        phys_vals = np.array(lbs) + norm_vals * (np.array(ubs) - np.array(lbs))
        return dict(zip(PARAM_NAMES, phys_vals))

    def run_multidelity(self, params_vector, fidelity='high', active_tasks=None):
        """
        [Debug Enhanced] 集成了 Softmax 聚合与详细日志
        """
        # 1. 参数解码
        raw_params = self._vector_to_dict(params_vector)
        base_params = self._clamp_params_by_config(raw_params)

        # 2. 任务解析
        tasks = []
        if active_tasks is None:
            tasks = list(GEOMETRIES.keys())
        else:
            # 如果用户指定了任务列表，必须严格匹配
            valid_tasks = [t for t in active_tasks if t in GEOMETRIES]

            # [新增] 调试检查：如果指定的任务一个都没找到，打印严重警告
            if not valid_tasks and active_tasks:
                print(
                    f"❌ [Driver Error] Request '{active_tasks}' NOT found in GEOMETRIES keys: {list(GEOMETRIES.keys())}")
                # 返回一个巨大的 Loss，强迫优化器意识到出问题了，而不是默默跑全量
                return {'loss': 1e6, 'features': {}, 'breakdown': {'error': 1e6}}

            tasks = valid_tasks

        # print(f"--- [Driver] Start Sim. Tasks: {tasks} ---")

        # 3. 循环仿真
        loss_breakdown = {}
        feature_cache = {}
        weighted_errors_list = []
        debug_anchor_info = []  # 用于日志
        rms_list = []  # [新增] 收集各个任务的 RMS

        for geo_key in tasks:
            geo_config = GEOMETRIES[geo_key].copy()
            geo_config['name'] = geo_key

            # --- 物理锚定逻辑 ---
            sim_params = base_params.copy()

            # 定义噪声组
            short_noise = ['dvt0', 'dvt1', 'dvt2', 'eta0', 'etab', 'dsub', 'pclm', 'pdiblc1', 'pdiblc2', 'rdsw']
            narrow_noise = ['k3', 'k3b', 'w0', 'dwg', 'dwb']
            small_noise = ['dvt0w', 'dvt1w', 'dvt2w']

            keys_to_reset = []
            anchor_reason = ""

            if 'cv' in geo_key.lower() or 'long' in geo_key.lower():
                keys_to_reset = short_noise + narrow_noise + small_noise
                anchor_reason = "Clean Short/Narrow/Small"
            elif 'short' in geo_key.lower():
                keys_to_reset = narrow_noise + small_noise
                anchor_reason = "Clean Narrow/Small"
            elif 'narrow' in geo_key.lower():
                keys_to_reset = short_noise + small_noise
                anchor_reason = "Clean Short/Small"

            reset_count = 0
            for k in keys_to_reset:
                if k in PARAM_NOMINALS:
                    sim_params[k] = PARAM_NOMINALS[k]
                    reset_count += 1

            # [Debug Log] 打印锚定情况
            if reset_count > 0:
                # print(f"    [{geo_key}] {anchor_reason}: Reset {reset_count} params to nominal.")
                pass

            # --- 运行仿真 ---
            meas_df = self.dm.get_data(geo_key)
            if meas_df is None or meas_df.empty:
                print(f"❌  [{geo_key}] Meas Data Missing!")
                loss_breakdown[geo_key] = 1e6
                weighted_errors_list.append(1e6)
                continue

            # 列名统一
            rename_map = {'Ids': 'ID', 'Cgg': 'CGG', 'Y': 'CGG', 'vgs': 'VGS', 'vds': 'VDS', 'vbs': 'VBS'}
            meas_df.rename(columns=rename_map, inplace=True)
            is_cv = 'cv' in geo_key.lower()
            if is_cv and 'CGG' not in meas_df.columns and 'Y' in meas_df.columns: meas_df['CGG'] = meas_df['Y']
            if not is_cv and 'ID' not in meas_df.columns and 'Y' in meas_df.columns: meas_df['ID'] = meas_df['Y']

            sim_df = run_simulation(sim_params, geo_config)

            # --- 计算 Loss ---
            if sim_df.empty:
                task_loss, task_rms = 10000.0, 100.0
            else:
                task_loss, task_rms = self._calculate_loss(sim_df, meas_df, geo_key)
            loss_breakdown[geo_key] = task_loss
            loss_breakdown[f"{geo_key}_RMS"] = task_rms  # 存下来方便 Debug
            rms_list.append(task_rms)  # 收集

            # 计算单项加权误差
            weight = geo_config.get('weight', 1.0)
            weighted_error = task_loss * weight
            weighted_errors_list.append(weighted_error)

            # print(f"    [{geo_key}] Loss={task_loss:.4f} * W({weight}) = {weighted_error:.4f}")

            # 提取特征
            if geo_key == 'long' and not sim_df.empty:
                feature_cache = self._extract_features(sim_df)

        # ====================================================
        # [创新点核心] Softmax Aggregation
        # ====================================================
        total_loss = 0.0
        if weighted_errors_list:
            err_tensor = torch.tensor(weighted_errors_list, dtype=torch.float32, device=DEVICE)
            beta = 10.0
            softmax_val = (1.0 / beta) * torch.logsumexp(beta * err_tensor, dim=0)
            alpha = 0.1
            linear_sum = err_tensor.sum()
            total_loss = softmax_val + alpha * linear_sum
            total_loss = total_loss.item()

            # [Debug Log] 打印聚合结果
            # err_str = ", ".join([f"{e:.2f}" for e in weighted_errors_list])
            # print(f"    [Softmax] Inputs=[{err_str}] -> Total={total_loss:.4f}")

        loss_breakdown['total'] = total_loss
        current_rms = max(rms_list) if rms_list else 100.0
        if not feature_cache: feature_cache = {'SS': 70.0, 'min_gm': 1e-6}

        return {
            'loss': total_loss,
            'features': feature_cache,
            'breakdown': loss_breakdown,
            'rms': current_rms
        }

    def _calculate_loss(self, sim_df, meas_df, geo_key):
        is_cv = 'cv' in geo_key.lower() or 'CGG' in meas_df.columns
        target_col = 'CGG' if is_cv else 'ID'

        if target_col not in sim_df.columns: return 1e6, 100.0  # 返回 Loss, RMS

        potential_bias = ['VGS', 'VDS', 'VBS']
        on_keys = [c for c in potential_bias if c in sim_df.columns and c in meas_df.columns]

        # --- 数据对齐 (保持不变) ---
        if not on_keys:
            min_len = min(len(sim_df), len(meas_df))
            y_sim = sim_df[target_col].values[:min_len]
            y_meas = meas_df[target_col].values[:min_len]
        else:
            meas_aligned = meas_df.copy()
            sim_aligned = sim_df.copy()
            for k in on_keys:
                meas_aligned[k] = meas_aligned[k].round(3)
                sim_aligned[k] = sim_aligned[k].round(3)

            meas_col, sim_col = f"{target_col}_meas", f"{target_col}_sim"
            meas_aligned.rename(columns={target_col: meas_col}, inplace=True)
            sim_aligned.rename(columns={target_col: sim_col}, inplace=True)

            merged = pd.merge(meas_aligned, sim_aligned, on=on_keys, how='inner')
            if merged.empty: return 1e6, 100.0
            y_meas = merged[meas_col].values
            y_sim = merged[sim_col].values

        # =========================================================
        # [核心逻辑] 回归经典：Hybrid Loss 用于优化，RMS 用于考核
        # =========================================================

        # 1. 计算 RMS (只作为 KPI 考核指标，不参与优化)
        # ---------------------------------------------------------
        if is_cv:
            # CV RMS (NRMSE %)
            meas_range = np.max(np.abs(y_meas)) - np.min(np.abs(y_meas)) + 1e-15
            rmse_val = np.sqrt(np.mean((y_sim - y_meas) ** 2))
            rms_percent = (rmse_val / meas_range) * 100.0
        else:
            # IV RMS (Relative Error %)
            # 过滤掉极小的电流噪音，只算主电流区的误差
            mask = np.abs(y_meas) > 1e-10
            if np.sum(mask) > 0:
                rel_error = (y_sim[mask] - y_meas[mask]) / y_meas[mask]
                rms_percent = np.sqrt(np.mean(rel_error ** 2)) * 100.0
                rms_percent = min(rms_percent, 100.0)  # 封顶显示
            else:
                rms_percent = 100.0

        # 2. 计算 Hybrid Loss (你之前的配方，GP 最爱)
        # ---------------------------------------------------------
        if is_cv:
            # CV Loss 可以直接用 RMS 或者 NRMSE
            opt_loss = rms_percent
        else:
            # IV Loss: Log + Linear 混合
            eps = 1e-18
            It = 1e-6
            val_meas = np.abs(y_meas) + eps
            val_sim = np.abs(y_sim) + eps

            log_diff = np.log10(val_sim) - np.log10(val_meas)
            rel = np.abs(val_sim - val_meas) / np.maximum(val_meas, It)
            rel = np.clip(rel, 0.0, 5.0)  # 限制单点误差爆炸

            tau = 0.25
            # 权重函数：大电流区 w->1 (看 Linear)，小电流区 w->0 (看 Log)
            w = 1.0 / (1.0 + np.exp(-(np.log10(val_meas) - np.log10(It)) / tau))

            per_point = (1.0 - w) * (log_diff ** 2) + w * (rel ** 2)

            # 你的魔法系数 40.0
            opt_loss = np.sqrt(np.mean(per_point)) * 40.0

        return opt_loss, rms_percent

    def _extract_features(self, df):
        feats = {'SS': 70.0, 'min_gm': 1e-6}
        try:
            if 'VGS' not in df.columns or 'ID' not in df.columns: return feats

            if 'VDS' in df.columns:
                min_vds = df['VDS'].min()
                target_df = df[abs(df['VDS'] - min_vds) < 0.01].copy()
            else:
                target_df = df.copy()

            target_df = target_df.drop_duplicates(subset=['VGS'])
            target_df = target_df.sort_values('VGS')

            id_val = target_df['ID'].abs().values
            vgs = target_df['VGS'].values

            if len(vgs) < 5: return feats

            gm = np.gradient(id_val, vgs)
            feats['min_gm'] = np.min(gm)

            sub_mask = (id_val > 1e-10) & (id_val < 1e-7)
            if np.sum(sub_mask) > 3:
                log_id = np.log10(id_val[sub_mask])
                sub_vgs = vgs[sub_mask]
                slope = np.polyfit(sub_vgs, log_id, 1)[0]
                if slope > 0:
                    feats['SS'] = (1.0 / slope) * 1000.0
                    # print(f"    [Features] SS={feats['SS']:.1f} mV/dec")
        except Exception:
            pass
        return feats