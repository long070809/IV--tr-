# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
from pathlib import Path

from config.device_setup import GEOMETRIES, PARAM_NAMES, PARAM_BOUNDS_DICT
from spice.spice_runner import run_simulation


class SpiceDriver:
    def __init__(self, data_manager):
        self.dm = data_manager
        # debug 对齐输出目录
        self.align_dir = Path("./debug_align")
        self.align_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------
    # 基础：参数钳位
    # -------------------------
    def _clamp_params_dict(self, params_dict):
        out = dict(params_dict)
        for k, v in list(out.items()):
            if k in PARAM_BOUNDS_DICT:
                lo, hi = PARAM_BOUNDS_DICT[k]
                out[k] = float(np.clip(v, lo, hi))
        return out

    # -------------------------
    # 核心：对齐 + loss（IV）
    # -------------------------
    def _align_and_score_iv(self, sim_df, meas_df, loss_mode="weighted", round_ndigits=3):
        """
        返回: loss, rms(%), align_ratio, merged_df
        """
        if sim_df is None or sim_df.empty or meas_df is None or meas_df.empty:
            return 1e6, 100.0, 0.0, pd.DataFrame()

        sim = sim_df.copy()
        meas = meas_df.copy()

        # 统一列名
        sim.columns = [c.strip().upper() for c in sim.columns]
        meas.columns = [c.strip().upper() for c in meas.columns]

        # 必备列
        for c in ["VGS", "VDS", "VBS", "ID"]:
            if c not in sim.columns:
                sim[c] = 0.0
            if c not in meas.columns:
                meas[c] = 0.0

        # round 以提升 merge 成功率
        for k in ["VGS", "VDS", "VBS"]:
            sim[k] = sim[k].astype(float).round(round_ndigits)
            meas[k] = meas[k].astype(float).round(round_ndigits)

        sim = sim.rename(columns={"ID": "ID_SIM"})
        meas = meas.rename(columns={"ID": "ID_MEAS"})

        merged = pd.merge(meas, sim, on=["VGS", "VDS", "VBS"], how="inner")

        align_ratio = float(len(merged) / max(len(meas), 1))

        if merged.empty:
            return 1e6, 100.0, 0.0, merged

        y_meas = merged["ID_MEAS"].astype(float).values
        y_sim = merged["ID_SIM"].astype(float).values

        # RMS（KPI）
        mask = np.abs(y_meas) > 1e-10
        if np.sum(mask) > 3:
            rel = (y_sim[mask] - y_meas[mask]) / y_meas[mask]
            rms = float(np.sqrt(np.mean(rel ** 2)) * 100.0)
            rms = min(rms, 100.0)
        else:
            rms = 100.0

        # loss（优化目标，后续你会重写，这里先给一个稳定版本）
        eps = 1e-18
        It = 1e-6

        if loss_mode == "log":
            a = np.log10(np.abs(y_sim) + eps)
            b = np.log10(np.abs(y_meas) + eps)
            loss = float(np.sqrt(np.mean((a - b) ** 2)) * 40.0)
        elif loss_mode == "linear":
            denom = np.maximum(np.abs(y_meas), It)
            rel = np.abs(y_sim - y_meas) / denom
            rel = np.clip(rel, 0.0, 5.0)
            loss = float(np.sqrt(np.mean(rel ** 2)) * 40.0)
        else:
            # weighted / hybrid：亚阈值更看 log，高电流更看相对误差
            val_meas = np.abs(y_meas) + eps
            val_sim = np.abs(y_sim) + eps

            log_diff = np.log10(val_sim) - np.log10(val_meas)
            rel = np.abs(val_sim - val_meas) / np.maximum(val_meas, It)
            rel = np.clip(rel, 0.0, 5.0)

            tau = 0.25
            w = 1.0 / (1.0 + np.exp(-(np.log10(val_meas) - np.log10(It)) / tau))
            per_point = (1.0 - w) * (log_diff ** 2) + w * (rel ** 2)

            loss = float(np.sqrt(np.mean(per_point)) * 40.0)

        return loss, rms, align_ratio, merged

    # -------------------------
    # ✅ 新增：run_stage（你 main 里要用的）
    # -------------------------
    def run_stage(self, sim_params_dict, stage, debug_align=False):
        """
        sim_params_dict: 物理参数 dict（主程序传进来的）
        stage: device_setup 里的 stage_cfg（含 active_params/target_curves/loss_mode）
        debug_align: True 时输出对齐 csv（你要求 main 必须检查对齐）
        """
        # 1) 参数钳位
        if not isinstance(sim_params_dict, dict):
            raise TypeError("run_stage 现在只接受 dict 形式的物理参数（key=参数名, val=物理值）")
        params = self._clamp_params_dict(sim_params_dict)

        stage_name = stage.get("name", "Stage")
        target_curves = stage.get("target_curves", ["all"])
        loss_mode = stage.get("loss_mode", "weighted")

        # 2) 选择几何（默认 long；你后续做 short/narrow/small 时可以在 stage 里加 geo_keys）
        geo_keys = stage.get("geo_keys", ["long"])
        # 兜底：如果你 stage 没写 geo_keys，但 long 不存在，就自动用所有 IV 几何
        if not geo_keys or any(g not in GEOMETRIES for g in geo_keys):
            geo_keys = [k for k in GEOMETRIES.keys() if "cv" not in k.lower()]

        # 3) 解析要跑的曲线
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
        curves = list(dict.fromkeys(curves))  # 去重保持顺序
        if not curves:
            curves = ["idvg_low"]

        # 4) 确保测量拆分存在
        if not hasattr(self.dm, "iv12") or not isinstance(self.dm.iv12, dict) or len(self.dm.iv12) == 0:
            if hasattr(self.dm, "build_iv_splits_12"):
                self.dm.build_iv_splits_12(export_csv=False)
            else:
                raise RuntimeError("DataManager 没有 iv12，也没有 build_iv_splits_12()，无法按曲线对齐。")

        breakdown = {}
        align_info = {}
        loss_list = []
        rms_list = []

        # 5) 逐几何、逐曲线调用 HSpice（三网表）
        for geo in geo_keys:
            if geo not in GEOMETRIES:
                continue

            geo_cfg = dict(GEOMETRIES[geo])
            geo_cfg["name"] = geo  # 给 runner 用来命名 debug

            for curve in curves:
                meas_key = f"{curve}_{geo}"
                meas_df = self.dm.iv12.get(meas_key)

                # 没有这份测量曲线就跳过
                if meas_df is None or meas_df.empty:
                    breakdown[f"{meas_key}"] = {"loss": 1e6, "rms": 100.0, "align": 0.0, "pts": 0}
                    loss_list.append(1e6)
                    rms_list.append(100.0)
                    align_info[meas_key] = 0.0
                    continue

                # ✅ 关键：每条曲线跑一个网表（你想要的调用关系）
                sim_df = run_simulation(params, geo_cfg, mode="IV", iv_task=curve)

                loss, rms, align_ratio, merged = self._align_and_score_iv(
                    sim_df, meas_df, loss_mode=loss_mode, round_ndigits=3
                )

                # 加权（可按几何权重）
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

                # debug 导出
                if debug_align:
                    tag = f"{stage_name}_{meas_key}".replace("/", "_").replace("\\", "_")
                    try:
                        meas_df.to_csv(self.align_dir / f"{tag}_MEAS.csv", index=False)
                        sim_df.to_csv(self.align_dir / f"{tag}_SIM.csv", index=False)
                        merged.to_csv(self.align_dir / f"{tag}_MERGED.csv", index=False)
                    except Exception:
                        pass

        # 6) 汇总
        if not loss_list:
            total_loss = 1e6
        else:
            # 已经乘了权重，做一个简单平均（你后续会重写）
            total_loss = float(np.mean(loss_list))

        total_rms = float(max(rms_list)) if rms_list else 100.0

        # 给 main 用的 align 输出：你可以打印这个
        # 也可以自己改成平均 align
        return {
            "loss": total_loss,
            "rms": total_rms,
            "align": align_info,
            "breakdown": breakdown
        }
