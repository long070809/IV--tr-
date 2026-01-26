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
        返回 merged_df + stats，并在 verbose=True 时打印对齐日志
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

        # 1) 拷贝 & 只保留必要列
        need_meas = list(bias_cols) + [y_meas]
        need_sim = list(bias_cols) + [y_sim]
        m = meas_df[need_meas].copy()
        s = sim_df[need_sim].copy()

        # 2) rounding：避免 0.0500000007 这种导致 merge 掉点
        for c in bias_cols:
            m[c] = m[c].astype(float).round(round_nd)
            s[c] = s[c].astype(float).round(round_nd)

        # 3) 统计重复点（同一 bias 出现多次）
        m_dup = m.duplicated(subset=bias_cols).sum()
        s_dup = s.duplicated(subset=bias_cols).sum()
        stats["dup_meas"] = int(m_dup)
        stats["dup_sim"] = int(s_dup)

        # 4) 去重（保留第一条），否则 merge 会膨胀
        m = m.drop_duplicates(subset=bias_cols, keep="first")
        s = s.drop_duplicates(subset=bias_cols, keep="first")

        # 5) merge 对齐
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

        # 6) 找缺失点示例（非常有用）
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

        # 必备列补全
        for c in ["VGS", "VDS", "VBS", "ID"]:
            if c not in sim.columns: sim[c] = 0.0
            if c not in meas.columns: meas[c] = 0.0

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

        # 取绝对值，防止 log 报错
        y_meas = np.abs(merged["ID_MEAS"].astype(float).values)
        y_sim = np.abs(merged["ID_SIM"].astype(float).values)

        # ---------------------------------------------------------------------
        # RMS (KPI 指标，仅用于人眼观察，不参与优化) - 保持不变
        # ---------------------------------------------------------------------
        mask = y_meas > 1e-15
        if np.sum(mask) > 3:
            rel = (y_sim[mask] - y_meas[mask]) / y_meas[mask]
            rms = float(np.sqrt(np.mean(rel ** 2)) * 100.0)
            rms = min(rms, 100.0)
        else:
            rms = 100.0

        # ---------------------------------------------------------------------
        # 🚀 [核心修改] Loss 计算：物理自适应软梯度 (Physics-Adaptive Soft-Gradient)
        # ---------------------------------------------------------------------
        eps = 1e-30
        # 定义物理分界电流 (根据论文思路，亚阈值与强反型的平滑过渡点)
        I_trans = 5e-7

        # [组件 A] Log 域误差 (关注数量级，Vth, 亚阈值斜率)
        log_sim = np.log10(y_sim + eps)
        log_meas = np.log10(y_meas + eps)
        diff_log = log_sim - log_meas
        loss_log_sq = diff_log ** 2

        # [组件 B] Linear 域软梯度误差 (关注驱动能力，Mobility, Vsat)
        # ⚡ 修改点 1: 放弃 np.clip，改用 log1p(abs(rel))
        # 解决了"误差过大时梯度消失"的问题
        denom = np.maximum(y_meas, 1e-9)
        rel_err = (y_sim - y_meas) / denom
        loss_lin_sq = (np.log1p(np.abs(rel_err))) ** 2

        if loss_mode == "log":
            # 纯 Log 模式 (Stage 1 推荐)
            loss = float(np.sqrt(np.mean(loss_log_sq)) * 40.0)

        elif loss_mode == "linear":
            # 线性模式也升级为软梯度，防止高误差时 Loss 饱和
            loss = float(np.sqrt(np.mean(loss_lin_sq)) * 40.0)

        else:
            # weighted / hybrid (默认推荐)
            # ⚡ 修改点 2: 引入 Sigmoid 平滑过渡权重
            # 参考 TCAD 论文的平滑预处理思想，避免硬切分带来的不可导问题

            # 计算权重 w:
            # I_meas << I_trans 时 w -> 1.0 (全看 Log)
            # I_meas >> I_trans 时 w -> 0.0 (全看 Linear)
            log_I_meas = np.log10(y_meas + eps)
            log_It = np.log10(I_trans)

            # k=4.0 控制过渡陡峭度，确保全域可导
            w = 1.0 / (1.0 + np.exp((log_I_meas - log_It) * 4.0))

            # 逐点物理区域加权融合
            weighted_sq_err = w * loss_log_sq + (1.0 - w) * loss_lin_sq

            loss = float(np.sqrt(np.mean(weighted_sq_err)) * 50.0)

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
