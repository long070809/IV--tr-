# -*- coding: utf-8 -*-#完成
import numpy as np
import pandas as pd
from pathlib import Path

from config.device_setup import GEOMETRIES, PARAM_NAMES, PARAM_BOUNDS_DICT
# Note: Ensure run_simulation in spice_runner.py accepts the raw params dict string or dict
from spice.spice_runner import run_simulation


class SpiceDriver:
    def __init__(self, data_manager):
        self.dm = data_manager
        # debug alignment output directory
        self.align_dir = Path("./debug_align")
        self.align_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------
    # Helper: Convert dict to SPICE string (CRITICAL FIX)
    # -------------------------
    # -------------------------
    # 🚀 [新增] 完美对标 MBP 的真实物理 RMS 误差计算
    # -------------------------
        # -------------------------
        # 🚀 [新增] 完美对标 MBP 的真实物理 RMS 误差计算 (已修复曲线最大值分母)
        # -------------------------
    def _compute_mbp_rms(self, y_meas, y_sim):
        """
        计算对标 MBP 软件的 RMS 误差 (Percentage)
        公式: RMS = sqrt( 1/N * sum( (mea_i - sim_i) / max(|mea|_max, |sim_i|) )^2 ) * 100%
        """
        eps = 1e-14

        # 🚀 [极其关键的修复] 获取整条测量曲线的全局最大值 (Ion)
        mea_max = np.max(np.abs(y_meas))

        # MBP 的精髓：分母使用曲线全局最大值，防止亚阈值区微小电流导致相对误差爆炸
        denom = np.maximum(mea_max, np.abs(y_sim))
        denom = np.maximum(denom, eps)

        rel_err = (y_meas - y_sim) / denom
        rms = np.sqrt(np.mean(rel_err ** 2)) * 100.0
        return float(rms)
    def _dict_to_spice_str(self, params):
        """
        Converts the parameter dictionary to a SPICE model string.
        CRITICAL: Only writes what is in 'params'. Does NOT look up defaults.
        """
        s = ""
        # Sort keys for consistent netlist generation (helps with caching/debugging)
        sorted_keys = sorted(params.keys())
        for k in sorted_keys:
            v = params[k]
            if v is not None:
                # Ensure values are formatted correctly for SPICE
                s += f"{k.upper()}={v:.6g} "
        return s

    # -------------------------
    # Basics: Parameter Clamping
    # -------------------------
    def _clamp_params_dict(self, params_dict, dynamic_bounds=None):
        out = dict(params_dict)
        # 🚀 [边界扩展配合] 如果传入了动态边界，就用动态边界截断，否则用默认边界
        bounds_to_use = dynamic_bounds if dynamic_bounds else PARAM_BOUNDS_DICT
        for k, v in list(out.items()):
            if k in bounds_to_use:
                lo, hi = bounds_to_use[k]
                out[k] = float(np.clip(v, lo, hi))
        return out

    def _align_and_report(
            self,
            meas_df: pd.DataFrame,
            sim_df: pd.DataFrame,
            y_meas: str,
            y_sim: str,
            bias_cols=("VGS", "VDS", "VBS"),
            round_nd=3,
            tag="",
            verbose=True,
            max_show_missing=5,
    ):
        """
        Returns merged_df + stats, and prints alignment logs if verbose=True
        """
        stats = {
            "tag": tag,
            "meas_n": 0, "sim_n": 0, "merged_n": 0,
            "hit_ratio": 0.0,
            "dup_meas": 0, "dup_sim": 0,
            "missing_meas_n": 0, "missing_sim_n": 0,
            "missing_meas_examples": [],
            "missing_sim_examples": [],
        }

        if meas_df is None or sim_df is None or meas_df.empty or sim_df.empty:
            if verbose:
                print(
                    f"    ❌ [Align] {tag} empty df: meas_empty={meas_df is None or meas_df.empty}, sim_empty={sim_df is None or sim_df.empty}")
            return pd.DataFrame(), stats

        # 1) Copy & keep only necessary columns
        need_meas = list(bias_cols) + [y_meas]
        need_sim = list(bias_cols) + [y_sim]
        m = meas_df[need_meas].copy()
        s = sim_df[need_sim].copy()

        # 2) rounding: avoid missing points like 0.0500000007 during merge
        for c in bias_cols:
            m[c] = m[c].astype(float).round(round_nd)
            s[c] = s[c].astype(float).round(round_nd)

        # 3) Count duplicates (same bias appearing multiple times)
        m_dup = m.duplicated(subset=bias_cols).sum()
        s_dup = s.duplicated(subset=bias_cols).sum()
        stats["dup_meas"] = int(m_dup)
        stats["dup_sim"] = int(s_dup)

        # 4) Deduplicate (keep first), otherwise merge will explode
        m = m.drop_duplicates(subset=bias_cols, keep="first")
        s = s.drop_duplicates(subset=bias_cols, keep="first")

        # 5) Merge alignment
        merged = pd.merge(
            m.rename(columns={y_meas: f"{y_meas}_meas"}),
            s.rename(columns={y_sim: f"{y_sim}_sim"}),
            on=list(bias_cols),
            how="inner",
        )

        stats["meas_n"] = int(len(m))
        stats["sim_n"] = int(len(s))
        stats["merged_n"] = int(len(merged))
        stats["hit_ratio"] = float(len(merged) / max(len(m), 1))

        # 6) Find missing point examples (very useful)
        if len(merged) < len(m) or len(merged) < len(s):
            meas_keys = set(map(tuple, m[list(bias_cols)].values.tolist()))
            sim_keys = set(map(tuple, s[list(bias_cols)].values.tolist()))
            miss_meas = list(meas_keys - sim_keys)
            miss_sim = list(sim_keys - meas_keys)
            stats["missing_meas_n"] = int(len(miss_meas))
            stats["missing_sim_n"] = int(len(miss_sim))
            stats["missing_meas_examples"] = miss_meas[:max_show_missing]
            stats["missing_sim_examples"] = miss_sim[:max_show_missing]

        if verbose:
            print(
                f"    ✅ [Align] {tag}: meas={stats['meas_n']} sim={stats['sim_n']} merged={stats['merged_n']} "
                f"hit={stats['hit_ratio']:.3f} | dup(meas/sim)={stats['dup_meas']}/{stats['dup_sim']}"
            )
            if stats["missing_meas_n"] > 0:
                print(f"       ↳ missing_in_sim: {stats['missing_meas_n']} ex={stats['missing_meas_examples']}")
            if stats["missing_sim_n"] > 0:
                print(f"       ↳ missing_in_meas: {stats['missing_sim_n']} ex={stats['missing_sim_examples']}")

        return merged, stats

    # -------------------------
    # Core: Align + Loss (IV)
    # -------------------------
    def _align_and_score_iv(self, sim_df, meas_df, loss_mode="weighted", round_ndigits=3, W=1e-6, L=1e-6,
                            shape_scale=1.0):
        """
        [User Requested Final Version + Physics Derivatives]

        Step 1 (vth_VBS0): 保持原样 (纯亚阈值，无干扰)。
        Step 2 (log): 保持原样 (修体效应)。
        Step 3 (linear): 🚀 新增 Gm/Gds 导数拟合，解决迁移率和饱和区问题。
        """
        if sim_df is None or sim_df.empty or meas_df is None or meas_df.empty:
            return 1e6, 100.0, 0.0, pd.DataFrame()

        sim = sim_df.copy()
        meas = meas_df.copy()

        # 1. Standardize
        sim.columns = [c.strip().upper() for c in sim.columns]
        meas.columns = [c.strip().upper() for c in meas.columns]
        for c in ["VGS", "VDS", "VBS", "ID"]:
            if c not in sim.columns: sim[c] = 0.0
            if c not in meas.columns: meas[c] = 0.0

        # Rounding
        for k in ["VGS", "VDS", "VBS"]:
            sim[k] = sim[k].astype(float).round(round_ndigits)
            meas[k] = meas[k].astype(float).round(round_ndigits)

        sim = sim.rename(columns={"ID": "ID_SIM"})
        meas = meas.rename(columns={"ID": "ID_MEAS"})

        # Merge
        merged = pd.merge(meas, sim, on=["VGS", "VDS", "VBS"], how="inner")

        # 🚀 [Filter 1] vth_VBS0 模式只看 Vbs=0
        if loss_mode == "vth_VBS0":
            merged = merged[np.abs(merged["VBS"]) < 0.01]
            if merged.empty:
                return 1e6, 100.0, 0.0, merged

        align_ratio = float(len(merged) / max(len(meas), 1))
        if merged.empty:
            return 1e6, 100.0, 0.0, merged

        y_meas = np.abs(merged["ID_MEAS"].astype(float).values)
        y_sim = np.abs(merged["ID_SIM"].astype(float).values)

        # ---------------------------------------------------------------------
        # Components (基础组件)
        # ---------------------------------------------------------------------
        eps = 1e-30
        aspect_ratio = W / (L + 1e-9)
        I_trans = 5e-6 * aspect_ratio

        # RMS (Debug)
        # 修正：先定义 mask 防止报错
        # 🚀 [修改] 使用 MBP 官方公式计算整条曲线的真实误差
        lin_mask = y_meas > 1e-12
        rms = self._compute_mbp_rms(y_meas, y_sim)
        # Log & Linear Errors
        log_sim = np.log10(y_sim + eps)
        log_meas = np.log10(y_meas + eps)
        loss_log_sq = (log_sim - log_meas) ** 2

        # 改进的 Linear Error 计算：
        # 初始化为0
        loss_lin_sq = np.zeros_like(y_meas)
        # 只计算大电流部分的相对误差平方 (避免除以零，且关注强反型)
        if np.sum(lin_mask) > 0:
            loss_lin_sq[lin_mask] = ((y_sim[lin_mask] - y_meas[lin_mask]) / y_meas[lin_mask]) ** 2

        # =====================================================================
        # 🚀 [新增核心] 物理导数误差 (Gm 和 Gds)
        # =====================================================================
        # 目的：通过拟合斜率，强制 ua, ub, vsat 归位
        val_loss_derivative = 0.0

        # 只有 linear 模式才开启这个计算 (节省算力)
        if loss_mode == "linear":
            val_loss_gm = 0.0
            val_loss_gds = 0.0

            gm_errors = []
            gds_errors = []

            # --- 1. 计算 Gm (Id-Vg 形状) ---
            if "VDS" in merged.columns:
                groups_vg = merged.groupby(["VDS", "VBS"])
                for _, group in groups_vg:
                    if len(group) < 5: continue
                    if (group["VGS"].max() - group["VGS"].min()) > 0.1:
                        g = group.sort_values("VGS")
                        id_s, id_m = np.abs(g["ID_SIM"].values), np.abs(g["ID_MEAS"].values)
                        x = g["VGS"].values

                        gm_s = np.gradient(id_s, x)
                        gm_m = np.gradient(id_m, x)

                        # 强反型区
                        valid_idx = id_m > I_trans
                        if np.sum(valid_idx) > 3:
                            # Gm 用相对误差通常没问题
                            denom = np.maximum(np.abs(gm_m[valid_idx]), 1e-12)
                            err = ((gm_s[valid_idx] - gm_m[valid_idx]) / denom) ** 2
                            gm_errors.append(np.mean(err))

            # --- 2. 计算 Gds (Id-Vd 形状 - 饱和特性) ---
            if "VGS" in merged.columns:
                groups_vd = merged.groupby(["VGS", "VBS"])
                for _, group in groups_vd:
                    if len(group) < 5: continue
                    if (group["VDS"].max() - group["VDS"].min()) > 0.1:
                        g = group.sort_values("VDS")
                        id_s, id_m = np.abs(g["ID_SIM"].values), np.abs(g["ID_MEAS"].values)
                        x = g["VDS"].values

                        gds_s = np.gradient(id_s, x)
                        gds_m = np.gradient(id_m, x)

                        # 1. 找到最大 Gds (线性区峰值)
                        max_gds_m = np.max(np.abs(gds_m))

                        # 2. 定义"关键形状区" (Active Region Mask)
                        # 只要 Gds > 2% 的峰值，就认为是关键区域 (包含了线性区 + 膝盖区 + 刚进入饱和的瞬间)
                        # 深度饱和区 (Gds ~ 0) 被排除在外
                        active_region_mask = np.abs(gds_m) > (0.1 * max_gds_m)

                        # 3. 使用 Log 域误差 (保留这个优点，平衡数量级)
                        gds_s_safe = np.maximum(gds_s, 1e-12)
                        gds_m_safe = np.maximum(gds_m, 1e-12)
                        log_gds_s = np.log10(gds_s_safe)
                        log_gds_m = np.log10(gds_m_safe)

                        base_err = (log_gds_s - log_gds_m) ** 2

                        # 4. 动态权重注入
                        # 关键区域：权重 x100 (强迫 Rdsw 和 Vsat 同时归位)
                        # 饱和区域：权重 x1 (由 Pclm 负责，不给太大压力)
                        weights = np.ones_like(base_err)
                        weights[active_region_mask] = 100.0  # 这里的权重一定要给够！

                        # 计算加权平均误差
                        weighted_err = np.mean(base_err * weights)
                        gds_errors.append(weighted_err)

            if gm_errors: val_loss_gm = np.mean(gm_errors)
            if gds_errors: val_loss_gds = np.mean(gds_errors)

        # =====================================================================
        # Ion Anchor & Correlation (保持原样)
        # =====================================================================
        val_loss_ion = 0.0
        if loss_mode != "vth_VBS0":
            ion_losses = []
            groups = merged.groupby(["VDS", "VBS"])
            for _, group in groups:
                if len(group) < 5 or (group["VGS"].max() - group["VGS"].min()) < 0.1: continue
                g = group.sort_values("VGS")
                id_s = np.abs(g["ID_SIM"].iloc[-1])
                id_m = np.abs(g["ID_MEAS"].iloc[-1])
                if id_m > 1e-12: ion_losses.append(min(((id_s - id_m) / id_m) ** 2, 50.0))
            val_loss_ion = np.mean(ion_losses) if ion_losses else 0.0

        loss_corr_val = 0.0
        corr_mask = (y_meas > 1e-12) & (y_meas < I_trans)
        if np.sum(corr_mask) > 5:
            l_s = log_sim[corr_mask]
            l_m = log_meas[corr_mask]
            if np.std(l_s) > 1e-6 and np.std(l_m) > 1e-6:
                r = np.corrcoef(l_s, l_m)[0, 1]
                loss_corr_val = 1.0 - r

        # ---------------------------------------------------------------------
        # Mode Selection (模式选择)
        # ---------------------------------------------------------------------

        if loss_mode == "vth_VBS0":
            # 🚀 [Step 1 纯净亚阈值版]
            # 保持你之前的完美逻辑：只看 Log + Corr
            valid_mask = (y_meas > 1e-10) & (y_meas < I_trans)

            if np.sum(valid_mask) > 3:
                term_log = np.mean(loss_log_sq[valid_mask])

                # 在纯净区重算 Corr
                l_s_pure = log_sim[valid_mask]
                l_m_pure = log_meas[valid_mask]
                term_corr = 0.0
                if np.std(l_s_pure) > 1e-6 and np.std(l_m_pure) > 1e-6:
                    r = np.corrcoef(l_s_pure, l_m_pure)[0, 1]
                    term_corr = 1.0 - r
            else:
                term_log = 100.0
                term_corr = 1.0

            combined = 100.0 * term_log + 50.0 * term_corr
            loss = float(np.sqrt(combined))

        elif loss_mode == "log":
            # Step 2: Body Effect
            slope_weight = 10.0 * shape_scale
            log_I_meas = np.log10(y_meas + eps)
            log_It = np.log10(I_trans)
            w = 1.0 / (1.0 + np.exp((log_I_meas - log_It) * 4.0))
            combined_err = w * (loss_log_sq + slope_weight * loss_corr_val)
            loss = float(np.sqrt(np.mean(combined_err)) * 50.0)

        elif loss_mode == "linear":
            # 🚀 [Step 3: Linear & Mobility & Saturation]
            # 修改点：增加了导数误差 (val_loss_derivative)

            # 1. 基础线性误差 (Pixel-wise) - 关注大电流
            log_I_meas = np.log10(y_meas + eps)
            log_It = np.log10(I_trans)
            # 这里的 Sigmoid 是为了让线性误差只在强反型区生效
            w_lin = 1.0 / (1.0 + np.exp(-(log_I_meas - log_It) * 4.0))
            base_lin_loss = np.mean(w_lin * loss_lin_sq)

            weight_gm = 10.0 * shape_scale

            # 🚀 Gds 决定输出曲线平坦度 (vsat, clm)
            # 因为我们用了归一化误差，数值较小，给个大权重强迫它修饱和区
            weight_gds = 50.0 * shape_scale

            # 3. 终点误差 (Ion)
            # 稍微降低一点 Ion 权重，不要让它为了这就牺牲形状
            ion_weight = 2.0 * shape_scale

            # 组合
            total_val = (base_lin_loss +
                         weight_gm * val_loss_gm +
                         weight_gds * val_loss_gds + ion_weight * val_loss_ion)

            loss = float(np.sqrt(total_val) * 40.0)


        else:

            # 🚀 [Global Polish Mode] (Stage 2 - 全局全域模式)

            # 策略：不分步骤，全域提取。同时兼顾亚阈值区(Log)和强反型区(Linear + 形状)。

            loss_components = {

                "idvg_log": [],  # 转移曲线亚阈值误差 (NEW: 约束 Vth 和 SS)

                "idvg_lin": [],  # 转移曲线强反型数值误差

                "idvg_gm": [],  # 转移曲线强反型斜率误差 (Mobility)

                "idvd_lin": [],  # 输出曲线数值误差

                "idvd_gds": []  # 输出曲线电导误差 (Saturation/Knee)

            }

            # =========================================================

            # Part A: 处理 Id-Vg 转移特性 (按 VDS, VBS 分组)

            # =========================================================

            if "VDS" in merged.columns:

                groups_vg = merged.groupby(["VDS", "VBS"])

                for _, group in groups_vg:

                    if len(group) < 5: continue

                    if (group["VGS"].max() - group["VGS"].min()) > 0.1:

                        g = group.sort_values("VGS")

                        # 拿到全量数据（为了计算正确的梯度）

                        id_s_full = np.abs(g["ID_SIM"].values)

                        id_m_full = np.abs(g["ID_MEAS"].values)

                        x_full = g["VGS"].values

                        # --- 1. 亚阈值区 (Log 误差) ---

                        # 过滤掉极小噪声，上限为 I_trans

                        mask_sub = (id_m_full > 1e-12) & (id_m_full <= I_trans)

                        if np.sum(mask_sub) > 3:
                            log_s = np.log10(id_s_full[mask_sub] + eps)

                            log_m = np.log10(id_m_full[mask_sub] + eps)

                            log_err = (log_s - log_m) ** 2

                            loss_components["idvg_log"].append(np.mean(log_err))

                        # --- 2. 强反型区 (Linear + Gm 误差) ---

                        mask_str = id_m_full > I_trans

                        if np.sum(mask_str) > 3:
                            # Linear Error (数值相对误差)

                            lin_err = ((id_s_full[mask_str] - id_m_full[mask_str]) / id_m_full[mask_str]) ** 2

                            loss_components["idvg_lin"].append(np.mean(lin_err))

                            # Gm Error (斜率误差)

                            # 注意：在全量数据上算完梯度再切片，保证物理意义正确

                            gm_s_full = np.gradient(id_s_full, x_full)

                            gm_m_full = np.gradient(id_m_full, x_full)

                            gm_s = gm_s_full[mask_str]

                            gm_m = gm_m_full[mask_str]

                            denom_gm = np.maximum(np.abs(gm_m), 1e-12)

                            gm_err = ((gm_s - gm_m) / denom_gm) ** 2

                            loss_components["idvg_gm"].append(np.mean(gm_err))

            # =========================================================

            # Part B: 处理 Id-Vd 输出特性 (按 VGS, VBS 分组)

            # =========================================================

            if "VGS" in merged.columns:

                groups_vd = merged.groupby(["VGS", "VBS"])

                for _, group in groups_vd:

                    if len(group) < 5: continue

                    if (group["VDS"].max() - group["VDS"].min()) > 0.1:

                        g = group.sort_values("VDS")

                        id_s = np.abs(g["ID_SIM"].values)

                        id_m = np.abs(g["ID_MEAS"].values)

                        x = g["VDS"].values

                        # 输出特性通常全量都在强反型，不过为了安全还是用 mask

                        mask = id_m > I_trans

                        if np.sum(mask) < 3: continue

                        # 1. Id-Vd Linear Error (数值误差) -> 约束 Rdsw, Vsat

                        lin_err = ((id_s[mask] - id_m[mask]) / id_m[mask]) ** 2

                        loss_components["idvd_lin"].append(np.mean(lin_err))

                        # 2. Gds Error (全域形状误差) -> 约束 Knee, Pclm

                        gds_s = np.gradient(id_s, x)

                        gds_m = np.gradient(id_m, x)

                        max_gds_m = np.max(np.abs(gds_m))

                        active_region_mask = np.abs(gds_m) > (0.02 * max_gds_m)

                        gds_s_safe = np.maximum(gds_s, 1e-12)

                        gds_m_safe = np.maximum(gds_m, 1e-12)

                        base_gds_err = (np.log10(gds_s_safe) - np.log10(gds_m_safe)) ** 2

                        gds_weights = np.ones_like(base_gds_err)

                        gds_weights[active_region_mask] = 100.0  # 重点修膝盖

                        weighted_gds_err = np.mean(base_gds_err * gds_weights)

                        loss_components["idvd_gds"].append(weighted_gds_err)

            # =========================================================

            # Part C: 加权汇总

            # =========================================================

            val_idvg_log = np.mean(loss_components["idvg_log"]) if loss_components["idvg_log"] else 0.0

            val_idvg_lin = np.mean(loss_components["idvg_lin"]) if loss_components["idvg_lin"] else 0.0

            val_idvg_gm = np.mean(loss_components["idvg_gm"]) if loss_components["idvg_gm"] else 0.0

            val_idvd_lin = np.mean(loss_components["idvd_lin"]) if loss_components["idvd_lin"] else 0.0

            val_idvd_gds = np.mean(loss_components["idvd_gds"]) if loss_components["idvd_gds"] else 0.0

            # 🚀 最终权重分配 (全域融合)

            # Id-Vg Log    : 100.0 (亚阈值极重要，直接决定Vth/SS)

            # Id-Vg Linear : 30.0  (强反型基准)

            # Id-Vg Gm     : 100.0 (形状比数值重要，修迁移率)

            # Id-Vd Linear : 30.0  (输出基准)

            # Id-Vd Gds    : 100.0 (膝盖形状最难修，给大权重)

            # Ion          : 200.0 (防止终点漂移)

            total_val = (

                    300.0 * val_idvg_log +

                    #30.0 * val_idvg_lin +

                    50.0 * val_idvg_gm +

                    #30.0 * val_idvd_lin +

                    50.0 * val_idvd_gds +



                    200.0 * val_loss_ion

            )

            loss = float(np.sqrt(total_val) * 10)

        return loss, rms, align_ratio, merged

    def _align_and_score_cv(self, sim_df, meas_df, round_ndigits=2):
        if sim_df is None or sim_df.empty or meas_df is None or meas_df.empty:
            return 1e6, 100.0, 0.0, pd.DataFrame()

        sim = sim_df.copy()
        meas = meas_df.copy()

        # 对齐列名
        for c in ["VGS", "CGG"]:
            if c not in sim.columns: sim[c] = 0.0
            if c not in meas.columns: meas[c] = 0.0

        # CV 通常是 -5.5 到 5.5，步长 0.1 或 0.05，保留 2 位小数对齐即可
        sim["VGS"] = sim["VGS"].astype(float).round(round_ndigits)
        meas["VGS"] = meas["VGS"].astype(float).round(round_ndigits)

        sim = sim.rename(columns={"CGG": "CGG_SIM"})
        meas = meas.rename(columns={"CGG": "CGG_MEAS"})

        # 根据 VGS 融合数据
        merged = pd.merge(meas, sim, on="VGS", how="inner")
        align_ratio = float(len(merged) / max(len(meas), 1))

        if merged.empty:
            return 1e6, 100.0, 0.0, merged

        y_meas = np.abs(merged["CGG_MEAS"].astype(float).values)
        y_sim = np.abs(merged["CGG_SIM"].astype(float).values)

        # --- 1. 计算数值相对误差 (Value Error) ---
        # 防止分母为 0，设置基底为最大电容的 1%
        max_cgg = np.max(y_meas)
        denom = np.maximum(y_meas, max_cgg * 0.01)

        rel_err = ((y_sim - y_meas) / denom) ** 2
        loss_val = np.mean(rel_err)

        # --- 2. 计算斜率误差 (Shape Error) ---
        # CV的斜率在耗尽区过渡时极为关键 (约束 Vth 和 Ndep)
        grad_m = np.gradient(y_meas, merged["VGS"].values)
        grad_s = np.gradient(y_sim, merged["VGS"].values)

        max_grad_m = np.max(np.abs(grad_m))
        grad_denom = np.maximum(np.abs(grad_m), max_grad_m * 0.05)

        grad_err = np.mean(((grad_s - grad_m) / grad_denom) ** 2)

        # --- 3. 汇总 Loss ---
        # 70% 权重给电容绝对值 (Toxe), 30% 权重给曲线形状 (Ndep, Ngate)
        total_loss = loss_val + 0.3 * grad_err

        # 放大数值，以便与 IV 的 Loss 数量级对齐，利于 TuRBO 优化
        loss = float(np.sqrt(total_loss) * 100.0)
        rms = self._compute_mbp_rms(y_meas, y_sim)
        return loss, rms, align_ratio, merged

        # -------------------------
        # ✅ Modified: run_stage (完美兼容 CV + IV 的终极版)
        # -------------------------
        # -------------------------

    '''
    def run_stage(self, sim_params_dict, stage, dynamic_bounds=None, debug_align=False):
        """
        sim_params_dict: Physical params dict (passed from main program)
        stage: stage_cfg from device_setup (contains active_params/target_curves/loss_mode)
        dynamic_bounds: 🚀 [新增] 动态自适应扩展的边界
        debug_align: True to output alignment csv (you requested main must check alignment)
        """
        # 1) Parameter Clamping
        if not isinstance(sim_params_dict, dict):
            raise TypeError(
                "run_stage now only accepts dict form physical parameters (key=param_name, val=physical_value)")

        # 🚀 [微调] 将 dynamic_bounds 传给截断函数
        params = self._clamp_params_dict(sim_params_dict, dynamic_bounds)

        stage_name = stage.get("name", "Stage")
        target_curves = stage.get("target_curves", ["all"])
        loss_mode = stage.get("loss_mode", "weighted")
        shape_weight_scale = stage.get("shape_weight_scale", 1.0)

        # 2) Select Geometry
        target_geo = stage.get("target_geometry", None)
        if target_geo:
            geo_keys = [target_geo]
        else:
            geo_keys = stage.get("geo_keys", ["long"])

        # Fallback check
        if not geo_keys or any(g not in GEOMETRIES for g in geo_keys):
            print(f"⚠️ Warning: Geometry {geo_keys} not found. Falling back to 'long'.")
            geo_keys = ["long"]

        # ========================================================
        # 识别当前是否为 CV 阶段
        # ========================================================
        is_cv = ("cv" in stage_name.lower() or "cgg" in target_curves or target_geo == "cv_macro")

        # 3) Parse curves to run
        curves = []
        if is_cv:
            # CV 阶段强制设置目标曲线为 cgg
            curves = ["cgg"]
        elif "all" in target_curves:
            curves = ["idvg_low", "idvg_high", "idvd"]
        else:
            for c in target_curves:
                s = str(c).lower()
                if "idvg_low" in s:
                    curves.append("idvg_low")
                elif "idvg_high" in s or "idvg_high_vd" in s:
                    curves.append("idvg_high")
                elif "idvd" in s:
                    curves.append("idvd")
        curves = list(dict.fromkeys(curves))  # Deduplicate keep order

        if not curves:
            curves = ["cgg"] if is_cv else ["idvg_low"]

        # 4) Ensure measurement splits exist (仅针对 IV)
        if not is_cv and (
                not hasattr(self.dm, "iv12") or not isinstance(self.dm.iv12, dict) or len(self.dm.iv12) == 0):
            if hasattr(self.dm, "build_iv_splits_12"):
                self.dm.build_iv_splits_12(export_csv=False)
            else:
                raise RuntimeError("DataManager has no iv12, and no build_iv_splits_12(), cannot align by curves.")

        breakdown = {}
        align_info = {}
        loss_list = []
        rms_list = []

        # 5) Run HSpice per Geometry per Curve
        for geo in geo_keys:
            if geo not in GEOMETRIES:
                continue

            geo_cfg = dict(GEOMETRIES[geo])
            geo_cfg["name"] = geo  # For runner to name debug files
            current_W = geo_cfg.get('W', 1e-6)
            current_L = geo_cfg.get('L', 1e-6)

            for curve in curves:

                # ========================================================
                # 🍎 [分支] CV 提取逻辑
                # ========================================================
                if is_cv:
                    meas_df = self.dm.get_data(geo)  # CV 数据直接从全量数据拿
                    if meas_df is None or meas_df.empty:
                        continue

                    sim_df = run_simulation(params, geo_cfg, mode="CV", iv_task="cgg")
                    loss, rms, align_ratio, merged = self._align_and_score_cv(sim_df, meas_df)
                    meas_key = f"cgg_{geo}"

                # ========================================================
                # 🍎 [分支] IV 提取逻辑 (完全保留你的原版代码！)
                # ========================================================
                else:
                    meas_key = f"{curve}_{geo}"
                    meas_df = self.dm.iv12.get(meas_key)

                    # Skip if no measurement curve exists
                    if meas_df is None or meas_df.empty:
                        continue

                    # run_simulation MUST use the values in 'params' to write the .model card
                    sim_df = run_simulation(params, geo_cfg, mode="IV", iv_task=curve)

                    loss, rms, align_ratio, merged = self._align_and_score_iv(
                        sim_df, meas_df, loss_mode=loss_mode, round_ndigits=3, W=current_W, L=current_L,
                        shape_scale=shape_weight_scale
                    )

                # --- 下面是 IV 和 CV 共用的后续处理（权重、导出等） ---

                # Weighting (by geometry weight)
                w = float(GEOMETRIES[geo].get("weight", 1.0))
                loss_list.append(loss * w)
                rms_list.append(rms)
                align_info[meas_key] = align_ratio

                breakdown[meas_key] = {
                    "loss": float(loss),
                    "rms": float(rms),
                    "align": float(align_ratio),
                    "pts": int(len(merged))
                }

                # Debug export
                if debug_align:
                    tag = f"{stage_name}_{meas_key}".replace("/", "_").replace("\\", "_")
                    try:
                        meas_df.to_csv(self.align_dir / f"{tag}_MEAS.csv", index=False)
                        sim_df.to_csv(self.align_dir / f"{tag}_SIM.csv", index=False)
                        merged.to_csv(self.align_dir / f"{tag}_MERGED.csv", index=False)
                    except Exception:
                        pass

        # 6) Summary
        if not loss_list:
            total_loss = 1e6
        else:
            total_loss = float(np.mean(loss_list))

        total_rms = float(np.mean(rms_list)) if rms_list else 100.0

        return {
            "loss": total_loss,
            "real_mse": total_rms,
            "align": align_info,
            "breakdown": breakdown
        }

    '''
    def run_stage(self, sim_params_dict, stage, dynamic_bounds=None, debug_align=False):
        """
        🚀 [终极魔改版] 完美支持 CV 与 IV (长短沟道) 在同一 Stage 混合评估
        """
        if not isinstance(sim_params_dict, dict):
            raise TypeError("run_stage now only accepts dict form physical parameters")

        params = self._clamp_params_dict(sim_params_dict, dynamic_bounds)
        stage_name = stage.get("name", "Stage")
        loss_mode = stage.get("loss_mode", "weighted")
        shape_weight_scale = stage.get("shape_weight_scale", 1.0)

        # 拿到当前阶段需要跑的所有几何尺寸 (例如: ["cv_macro", "long", "short"])
        geo_keys = stage.get("geo_keys", ["long"])
        target_curves = stage.get("target_curves", ["all"])

        breakdown = {}
        align_info = {}
        loss_list = []
        rms_list = []

        # ========================================================
        # 🍎 核心循环：针对传进来的每一个 Geometry，自动分配物理引擎
        # ========================================================
        for geo in geo_keys:
            if geo not in GEOMETRIES:
                continue

            geo_cfg = dict(GEOMETRIES[geo])
            geo_cfg["name"] = geo
            current_W = geo_cfg.get('W', 1e-6)
            current_L = geo_cfg.get('L', 1e-6)
            geo_weight = float(geo_cfg.get("weight", 1.0))

            # 动态判定当前这个 geo 是不是 CV
            is_current_geo_cv = (geo == "cv_macro")

            if is_current_geo_cv:
                # -------------------------
                # 🍏 跑 CV 分支
                # -------------------------
                meas_df = self.dm.get_data(geo)
                if meas_df is None or meas_df.empty: continue

                sim_df = run_simulation(params, geo_cfg, mode="CV", iv_task="cgg")
                loss, rms, align_ratio, merged = self._align_and_score_cv(sim_df, meas_df)

                # CV Loss 放大权重，强迫 Toxe 和 Ndep 优先归位
                weighted_loss = loss * geo_weight * 2.0
                loss_list.append(weighted_loss)
                rms_list.append(rms)

                meas_key = f"cgg_{geo}"
                align_info[meas_key] = align_ratio
                breakdown[meas_key] = {"loss": float(loss), "rms": float(rms), "pts": int(len(merged))}

            else:
                # -------------------------
                # 🍎 跑 IV 分支 (长/短沟道)
                # -------------------------
                # 解析需要跑的 IV 曲线
                if "all" in target_curves:
                    iv_curves = ["idvg_low", "idvg_high", "idvd"]
                else:
                    iv_curves = [c for c in target_curves if c != "cgg"]

                for curve in iv_curves:
                    meas_key = f"{curve}_{geo}"
                    meas_df = self.dm.iv12.get(meas_key)
                    if meas_df is None or meas_df.empty: continue

                    sim_df = run_simulation(params, geo_cfg, mode="IV", iv_task=curve)
                    loss, rms, align_ratio, merged = self._align_and_score_iv(
                        sim_df, meas_df, loss_mode=loss_mode, round_ndigits=3,
                        W=current_W, L=current_L, shape_scale=shape_weight_scale
                    )

                    weighted_loss = loss * geo_weight
                    loss_list.append(weighted_loss)
                    rms_list.append(rms)

                    align_info[meas_key] = align_ratio
                    breakdown[meas_key] = {"loss": float(loss), "rms": float(rms), "pts": int(len(merged))}

        # 6) 终极 Global Loss 汇总
        if not loss_list:
            total_loss = 1e6
        else:
            # 直接把 CV 和 所有 IV 的 Loss 求平均，形成最终的 Global Objective
            total_loss = float(np.sum(loss_list))

        total_rms = float(max(rms_list)) if rms_list else 100.0

        return {
            "loss": total_loss,
            "rms": total_rms,
            "align": align_info,
            "breakdown": breakdown
        }
