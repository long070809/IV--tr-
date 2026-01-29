# -*- coding: utf-8 -*-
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
    def _clamp_params_dict(self, params_dict):
        out = dict(params_dict)
        for k, v in list(out.items()):
            if k in PARAM_BOUNDS_DICT:
                lo, hi = PARAM_BOUNDS_DICT[k]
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
        [Modified] Added loss_mode == "log_slope"
        """
        if sim_df is None or sim_df.empty or meas_df is None or meas_df.empty:
            return 1e6, 100.0, 0.0, pd.DataFrame()

        sim = sim_df.copy()
        meas = meas_df.copy()

        # Standardize column names
        sim.columns = [c.strip().upper() for c in sim.columns]
        meas.columns = [c.strip().upper() for c in meas.columns]

        # Ensure necessary columns exist
        for c in ["VGS", "VDS", "VBS", "ID"]:
            if c not in sim.columns: sim[c] = 0.0
            if c not in meas.columns: meas[c] = 0.0

        # Round to improve merge success rate
        for k in ["VGS", "VDS", "VBS"]:
            sim[k] = sim[k].astype(float).round(round_ndigits)
            meas[k] = meas[k].astype(float).round(round_ndigits)

        sim = sim.rename(columns={"ID": "ID_SIM"})
        meas = meas.rename(columns={"ID": "ID_MEAS"})

        merged = pd.merge(meas, sim, on=["VGS", "VDS", "VBS"], how="inner")
        align_ratio = float(len(merged) / max(len(meas), 1))

        if merged.empty:
            return 1e6, 100.0, 0.0, merged

        # Take absolute values
        y_meas = np.abs(merged["ID_MEAS"].astype(float).values)
        y_sim = np.abs(merged["ID_SIM"].astype(float).values)

        # ---------------------------------------------------------------------
        # RMS (Unchanged)
        # ---------------------------------------------------------------------
        mask = y_meas > 1e-15
        if np.sum(mask) > 3:
            rel = (y_sim[mask] - y_meas[mask]) / y_meas[mask]
            rms = float(np.sqrt(np.mean(rel ** 2)) * 100.0)
            rms = min(rms, 100.0)
        else:
            rms = 100.0

        # ---------------------------------------------------------------------
        # Loss Calculation
        # ---------------------------------------------------------------------
        eps = 1e-30
        aspect_ratio = W / (L + 1e-9)
        # Dynamic I_trans
        I_trans = 5e-6 * aspect_ratio

        # [Component A] Log Domain Absolute Error
        log_sim = np.log10(y_sim + eps)
        log_meas = np.log10(y_meas + eps)
        loss_log_sq = (log_sim - log_meas) ** 2

        # [Component B] Linear Domain Error
        denom = np.maximum(y_meas, 1e-9)
        loss_lin_sq = (np.log1p(np.abs((y_sim - y_meas) / denom))) ** 2

        # ---------------------------------------------------------------------
        # 🚀 [New Component] Shape Correlation Loss - For Slopes
        # ---------------------------------------------------------------------
        loss_corr_val = 0.0

        # Only calculate correlation in true subthreshold region (filter noise and strong inversion)
        corr_mask = (y_meas > 1e-12) & (y_meas < I_trans)

        if np.sum(corr_mask) > 5:
            # Must group by VDS/VBS, otherwise multiple curves mixing messes up correlation
            groups = merged[corr_mask].groupby(["VDS", "VBS"])
            corr_errors = []

            for _, group in groups:
                if len(group) < 4: continue

                # Sort by VGS to ensure we are calculating curve shape
                g = group.sort_values("VGS")

                l_s = np.log10(np.abs(g["ID_SIM"].values) + eps)
                l_m = np.log10(np.abs(g["ID_MEAS"].values) + eps)

                # Calculate Pearson Correlation
                if np.std(l_s) < 1e-9 or np.std(l_m) < 1e-9:
                    r = 0.0
                else:
                    # np.corrcoef returns matrix, take [0,1] element
                    r = np.corrcoef(l_s, l_m)[0, 1]

                # Loss = 1 - r (closer to 1 is better, so smaller Loss is better)
                # This Loss is insensitive to shift, only sensitive to slope/curvature
                corr_errors.append(1.0 - r)

            if corr_errors:
                loss_corr_val = np.mean(corr_errors)

        # ---------------------------------------------------------------------
        # Mode Selection
        # ---------------------------------------------------------------------

        if loss_mode == "log":
            # 🚀 [修改开始] 将斜率计算融入 Log 模式
            # -----------------------------------------------------------
            # 目的：同时优化 Vth (决定曲线位置) 和 nfactor (决定曲线斜率)
            # 策略：Loss = (Log绝对误差) + 权重 * (斜率相关性误差)
            # -----------------------------------------------------------

            # 1. 定义斜率误差的权重
            # loss_corr_val (1 - r) 通常很小 (0.0~0.1)，而 Log 误差较大。
            # 我们需要给斜率一个较大的权重，让优化器"重视"它。
            # 这里给 100.0 作为基础，你可以通过外部 shape_scale 调节强弱。
############修改 权重改成了10
############修改 权重改成了10
############修改 权重改成了10
            slope_weight = 100.0 * shape_scale

            # 2. 计算亚阈值区域权重 w
            # 我们只关心亚阈值区 (电流小的地方)，不希望线性区的大电流干扰 Vth 的提取。
            # w: 当 Id_meas << I_trans 时接近 1.0，进入线性区后迅速衰减为 0.0
            log_I_meas = np.log10(y_meas + eps)
            log_It = np.log10(I_trans)
            w = 1.0 / (1.0 + np.exp((log_I_meas - log_It) * 4.0))
#####################
            loss_log_sq_WEIGHT = 1
            # 3. 组合误差
            # loss_log_sq: 保证位置对齐 (Vth)
            # loss_corr_val: 保证形状平行 (nfactor)
            # 即使 loss_corr_val 是标量，加在这里相当于给每个点都增加了一个"形状惩罚"
            combined_err = w * (loss_log_sq *  loss_log_sq_WEIGHT + slope_weight * loss_corr_val)

            # 4. 计算最终 Loss
            loss = float(np.sqrt(np.mean(combined_err)) * 50.0)
            # 🚀 [修改结束]

        elif loss_mode == "log_slope":
            # 🚀 [New Mode] Subthreshold Slope Mode (Stage 2 Fine Tuning)
            # Core idea: Absolute error (log_sq) weight is lower, Shape error (corr) weight is extremely high!

            # Base shape weight (Correlation value is small, usually 0.00x, so needs large weight)
            BASE_SHAPE_W = 500.0

            # Final weight = Base * External scale (Stage 2 passed 10.0)
            final_shape_w = BASE_SHAPE_W * shape_scale

            # Combine: Log Absolute Error + Strong Shape Error
            # Note: loss_corr_val is scalar, broadcast added to loss_log_sq
            # This means every point's Loss carries the penalty of "entire line shape is wrong"

            # Only calculate Loss in subthreshold region, ignore linear region
            # Use w weight (when current is small w->1, current is large w->0)
            log_I_meas = np.log10(y_meas + eps)
            log_It = np.log10(I_trans)
            w = 1.0 / (1.0 + np.exp((log_I_meas - log_It) * 4.0))

            combined_err = w * (loss_log_sq + final_shape_w * loss_corr_val)

            loss = float(np.sqrt(np.mean(combined_err)) * 50.0)

        elif loss_mode == "linear":
            # Linear Region Mode
            loss = float(np.sqrt(np.mean(loss_lin_sq)) * 40.0)

        else:
            # weighted (default) - can also add a little shape constraint
            log_I_meas = np.log10(y_meas + eps)
            log_It = np.log10(I_trans)
            w = 1.0 / (1.0 + np.exp((log_I_meas - log_It) * 4.0))

            # In normal mode, give shape weight a small value, like 20
            # Or just don't add it, keep as is
            weighted_sq_err = w * loss_log_sq + (1.0 - w) * loss_lin_sq

            loss = float(np.sqrt(np.mean(weighted_sq_err)) * 50.0)

        return loss, rms, align_ratio, merged

    # -------------------------
    # ✅ Modified: run_stage
    # -------------------------
    def run_stage(self, sim_params_dict, stage, debug_align=False):
        """
        sim_params_dict: Physical params dict (passed from main program)
        stage: stage_cfg from device_setup (contains active_params/target_curves/loss_mode)
        debug_align: True to output alignment csv (you requested main must check alignment)
        """
        # 1) Parameter Clamping
        if not isinstance(sim_params_dict, dict):
            raise TypeError(
                "run_stage now only accepts dict form physical parameters (key=param_name, val=physical_value)")

        # 🚀 [CRITICAL FIX]
        # Only clamp what is passed in. Do NOT merge with global defaults here!
        # This ensures sim_params_dict (which contains Long Channel + Active Short Channel) is preserved.
        params = self._clamp_params_dict(sim_params_dict)

        stage_name = stage.get("name", "Stage")
        target_curves = stage.get("target_curves", ["all"])
        loss_mode = stage.get("loss_mode", "weighted")
        shape_weight_scale = stage.get("shape_weight_scale", 1.0)

        # 2) Select Geometry (Default long; add geo_keys in stage for short/narrow/small later)
        target_geo = stage.get("target_geometry", None)

        if target_geo:
            # If short is specified, only run short
            geo_keys = [target_geo]
        else:
            # Compatible with old logic: look at geo_keys list, or default to long
            geo_keys = stage.get("geo_keys", ["long"])

        # Fallback check
        if not geo_keys or any(g not in GEOMETRIES for g in geo_keys):
            print(f"⚠️ Warning: Geometry {geo_keys} not found. Falling back to 'long'.")
            geo_keys = ["long"]

        # 3) Parse curves to run
        curves = []
        if "all" in target_curves:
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
            curves = ["idvg_low"]

        # 4) Ensure measurement splits exist
        if not hasattr(self.dm, "iv12") or not isinstance(self.dm.iv12, dict) or len(self.dm.iv12) == 0:
            if hasattr(self.dm, "build_iv_splits_12"):
                self.dm.build_iv_splits_12(export_csv=False)
            else:
                raise RuntimeError("DataManager has no iv12, and no build_iv_splits_12(), cannot align by curves.")

        breakdown = {}
        align_info = {}
        loss_list = []
        rms_list = []

        # 5) Run HSpice per Geometry per Curve (Netlist Triad)
        for geo in geo_keys:
            if geo not in GEOMETRIES:
                continue

            geo_cfg = dict(GEOMETRIES[geo])
            geo_cfg["name"] = geo  # For runner to name debug files
            current_W = geo_cfg.get('W', 1e-6)
            current_L = geo_cfg.get('L', 1e-6)

            for curve in curves:
                meas_key = f"{curve}_{geo}"
                meas_df = self.dm.iv12.get(meas_key)

                # Skip if no measurement curve exists
                if meas_df is None or meas_df.empty:
                    # Penalty for missing data? Or just skip. Usually skip.
                    # breakdown[f"{meas_key}"] = {"loss": 1e6, "rms": 100.0, "align": 0.0, "pts": 0}
                    continue

                # ✅ Critical: Pass the clean 'params' dictionary directly
                # run_simulation MUST use the values in 'params' to write the .model card
                sim_df = run_simulation(params, geo_cfg, mode="IV", iv_task=curve)

                loss, rms, align_ratio, merged = self._align_and_score_iv(
                    sim_df, meas_df, loss_mode=loss_mode, round_ndigits=3, W=current_W, L=current_L,
                    shape_scale=shape_weight_scale
                )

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

        total_rms = float(max(rms_list)) if rms_list else 100.0

        return {
            "loss": total_loss,
            "rms": total_rms,
            "align": align_info,
            "breakdown": breakdown
        }