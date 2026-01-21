# -*- coding: utf-8 -*-
import os
os.environ["OMP_NUM_THREADS"] = "1"

import torch
from tqdm import tqdm
from pathlib import Path
import sys
import math

sys.path.append(str(Path(__file__).resolve().parent))

from config.device_setup import (
    PARAM_BOUNDS_DICT,
    PARAM_NAMES,
    EXTRACTION_STAGES_IV_LONG,
)
from config.turbo_settings import DEVICE, DTYPE, BATCH_SIZE

from data.data_manager import DataManager
from spice.spice_driver import SpiceDriver
from optimizer.turbo_agent import HeterogeneousTurboAgent

PARAM_BOUNDS = PARAM_BOUNDS_DICT

OUTPUT_DIR = Path("./extraction_results")
OUTPUT_DIR.mkdir(exist_ok=True)


def normalize_params(phys_dict, active_names):
    vals = []
    for name in active_names:
        low, high = PARAM_BOUNDS[name]
        p_val = phys_dict.get(name, (low + high) / 2.0)
        norm = (p_val - low) / (high - low + 1e-30)
        norm = max(0.0, min(1.0, norm))
        vals.append(norm)
    return torch.tensor([vals], dtype=DTYPE, device=DEVICE)


def denormalize_params(norm_tensor, active_names):
    if not torch.is_tensor(norm_tensor):
        norm_tensor = torch.tensor(norm_tensor, dtype=DTYPE, device=DEVICE)
    norm_np = norm_tensor.detach().cpu().numpy().flatten()
    out = {}
    for i, name in enumerate(active_names):
        low, high = PARAM_BOUNDS[name]
        out[name] = float(low + norm_np[i] * (high - low))
    return out


def main():
    print("=" * 60)
    print(">>> [Main] BSIM Parameter Extraction Pipeline Start")
    print(f"    DEVICE: {DEVICE}")
    print("=" * 60 + "\n")

    # 1) 数据
    dm = DataManager()
    dm.load_all_data()
    if hasattr(dm, "build_iv_splits_12"):
        dm.build_iv_splits_12(export_csv=False)

    # 2) Driver
    driver = SpiceDriver(dm)

    # 3) 初始全局参数池（物理值）
    current_best_params = {k: (v[0] + v[1]) / 2.0 for k, v in PARAM_BOUNDS.items()}

    # 4) 分阶段优化
    for stage_idx, stage_cfg in enumerate(EXTRACTION_STAGES_IV_LONG):
        stage_name = stage_cfg["name"]
        active_names = stage_cfg["active_params"]
        target_curves = stage_cfg["target_curves"]
        max_iters = int(stage_cfg["max_iters"])

        print(f"\n>>> 🚀 Stage [{stage_idx + 1}/{len(EXTRACTION_STAGES_IV_LONG)}]: {stage_name}")
        print(f"    - Active ({len(active_names)}): {active_names}")
        print(f"    - Curves: {target_curves}")

        dim = len(active_names)
        bounds_tensor = torch.zeros((2, dim), dtype=DTYPE, device=DEVICE)
        bounds_tensor[1] = 1.0

        agent = HeterogeneousTurboAgent(
            bounds=bounds_tensor,
            active_param_names=active_names,
            n_trust_regions=4,
            batch_size=BATCH_SIZE
        )

        # ✅ Warm center
        center_norm = normalize_params(current_best_params, active_names)
        print(f"    🔥 Warm Center (Norm): {[f'{x:.3f}' for x in center_norm[0].tolist()]}")

        # ✅ 对齐检查：你要求 main 必须有
        # driver.run_stage 需要支持 debug_align=True，并返回 result['align']（dict or float）
        try:
            pre = driver.run_stage(current_best_params, stage=stage_cfg, debug_align=True)
            if isinstance(pre, dict) and "align" in pre:
                print(f"    ✅ [AlignCheck] {pre['align']}")
            else:
                print("    ⚠️ [AlignCheck] run_stage 没返回 align 信息，请在 driver.run_stage 增加 align_ratio 输出。")
        except Exception as e:
            print(f"    ⚠️ [AlignCheck] run_stage(debug_align=True) 调用失败: {e}")
            print("    ⚠️ 你必须先保证：run_stage 能跑通且返回对齐信息。")

        # ✅ 预算修复：每轮 ask() 会生成 n_tr * batch_size 个点
        sims_per_loop = agent.total_batch
        n_loops = max(1, math.ceil(max_iters / sims_per_loop))

        pbar = tqdm(range(n_loops), desc=f"Optimizing {stage_name}")

        best_stage_loss = 1e30
        best_stage_rms = 100.0

        for _ in pbar:
            # A) ask
            candidates_norm = agent.ask(x_center=center_norm)

            # B) eval batch
            batch_obj = []  # maximize obj = -loss
            for i in range(candidates_norm.shape[0]):
                cand_phys = denormalize_params(candidates_norm[i], active_names)

                sim_params_dict = current_best_params.copy()
                sim_params_dict.update(cand_phys)

                # ✅ 关键：run_stage 建议直接吃“物理 dict”，不要再拼 full_param_vector
                result = driver.run_stage(sim_params_dict, stage=stage_cfg, debug_align=False)

                loss_val = float(result["loss"])
                rms_val = float(result.get("rms", 100.0))
                obj = -loss_val
                batch_obj.append(obj)

                if loss_val < best_stage_loss:
                    best_stage_loss = loss_val
                    best_stage_rms = rms_val
                    current_best_params.update(cand_phys)

                    pbar.set_postfix({
                        "Loss": f"{loss_val:.4f}",
                        "RMS": f"{rms_val:.2f}%"
                    })

            # C) tell
            batch_Y = torch.tensor(batch_obj, dtype=DTYPE, device=DEVICE).view(-1, 1)
            agent.tell(candidates_norm, batch_Y)

        # stage end
        print(f"    ✅ {stage_name} 完成 | Loss={best_stage_loss:.4f}, RMS={best_stage_rms:.2f}%")

        ckpt_path = OUTPUT_DIR / f"best_params_{stage_name}.pt"
        torch.save(current_best_params, ckpt_path)
        with open(OUTPUT_DIR / f"best_params_{stage_name}.txt", "w", encoding="utf-8") as f:
            for k, v in current_best_params.items():
                f.write(f"{k} = {v}\n")

    print("\n" + "=" * 60)
    print("🏆 >>> 全部流程结束！")
    print(f"    最终参数已保存至: {OUTPUT_DIR}")
    print("=" * 60)
    for k, v in current_best_params.items():
        print(f"  {k}: {v:.6g}")


if __name__ == "__main__":
    main()
