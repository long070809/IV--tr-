# -*- coding: utf-8 -*-
import os


import torch
from tqdm import tqdm
from pathlib import Path
import sys
import math
import re
import concurrent.futures
import multiprocessing
torch.set_num_threads(multiprocessing.cpu_count())
sys.path.append(str(Path(__file__).resolve().parent))

from config.device_setup import (
    PARAM_BOUNDS_DICT,
    PARAM_NAMES,
    EXTRACTION_STAGES_IV_LONG,
)
from config.turbo_settings import DEVICE, DTYPE, BATCH_SIZE, MODEL_CARD_PATH,MAX_WORKERS

from data.data_manager import DataManager
from spice.spice_driver import SpiceDriver
from optimizer.turbo_agent import HeterogeneousTurboAgent

PARAM_BOUNDS = PARAM_BOUNDS_DICT

OUTPUT_DIR = Path("./extraction_results")
OUTPUT_DIR.mkdir(exist_ok=True)


# =========================================================
# helper 1) 从模板 .l 读出标称参数（作为 base）
# =========================================================
def load_params_from_model_card(model_card_path, param_names):
    """
    从 BSIM 模型卡(.l)里把 param_names 对应的数值读出来，形成 dict。
    读不到的返回 None（后面再用 bounds 中点兜底）。
    """
    path = Path(model_card_path)
    if not path.exists():
        print(f"⚠️ [ModelCard] 模板不存在: {path}")
        return {name: None for name in param_names}

    text = path.read_text(encoding="utf-8", errors="ignore") #把文件读成字符串
    out = {}

    for name in param_names:
        # 兼容开头、空格、换行、+ continuation 等
        pat = re.compile(
            rf"(?:^|\s|\+)\s*{re.escape(name)}\s*=\s*([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)",
            re.IGNORECASE
        )
        m = pat.search(text)
        out[name] = float(m.group(1)) if m else None

    return out


# =========================================================
# helper 2) 写回模型卡：只替换指定参数（others 保持模板原样）
# =========================================================
def save_model_card_from_template(template_path, output_path, params_to_write):
    """
    params_to_write: dict {param_name: value}
    只替换模板中能匹配到的参数项，其他内容不动。
    """
    template_path = Path(template_path)
    if not template_path.exists():
        print(f"❌ [ModelCard] 模板不存在，无法保存: {template_path}")
        return

    content = template_path.read_text(encoding="utf-8", errors="ignore")

    replaced = 0
    for key, val in params_to_write.items():
        pattern = re.compile(
            rf"(\b{re.escape(key)}\b\s*=\s*)(['\"]?[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?['\"]?)",
            re.IGNORECASE
        )
        if pattern.search(content):
            content = pattern.sub(rf"\g<1>{val:.6g}", content)
            replaced += 1

    Path(output_path).write_text(content, encoding="utf-8")
    print(f"\n✅ [ModelCard] Saved: {Path(output_path).resolve()}")
    print(f"✅ [ModelCard] Replaced params: {replaced}/{len(params_to_write)}")


def normalize_params(phys_dict, active_names):
    vals = []
    for name in active_names:
        low, high = PARAM_BOUNDS[name]
        p_val = phys_dict.get(name, (low + high) / 5.0)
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


# main.py 需要导入这两个库
import time
import threading


def evaluate_one_candidate(args):
    """
    Worker Function: 增加并行调试日志
    """
    cand_phys, base_params, driver, stage_cfg = args

    # 1. 获取当前线程的名字 (例如 Thread-1, Thread-2...)
    t_name = threading.current_thread().name
    # 简写一下名字，方便看 (例如 T1, T2)
    short_name = t_name.replace("ThreadPoolExecutor-0_", "T")

    sim_params = base_params.copy()
    sim_params.update(cand_phys)

    # 记录开始时间
    start_time = time.time()
    # 打印开始信号 (用 >>> 表示开始)
    print(f"  >>> [{short_name}] Start Sim")

    # --- 真正跑仿真的地方 ---
    # 注意：debug_align=False 是必须的，防止多线程写同一个 debug 文件冲突
    result = driver.run_stage(sim_params, stage=stage_cfg, debug_align=False)
    # -----------------------

    # 记录结束时间
    end_time = time.time()
    duration = end_time - start_time

    loss_val = float(result["loss"])
    rms_val = float(result.get("rms", 100.0))

    # 打印结束信号 (用 <<< 表示结束，带上耗时)
    print(f"  <<< [{short_name}] Done. Loss={loss_val:.2f} (Time: {duration:.2f}s)")

    return loss_val, rms_val, cand_phys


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

    # =========================================================
    # 3) 初始全局参数池（物理值）
    #    ✅ 改成：优先从模板 .l 读取标称值；读不到再用 bounds 中点兜底
    # =========================================================
    model_base = load_params_from_model_card(MODEL_CARD_PATH, PARAM_NAMES)
    current_best_params = {}
    for name in PARAM_NAMES:
        if model_base.get(name) is not None:
            current_best_params[name] = model_base[name]
        else:
            low, high = PARAM_BOUNDS[name]
            current_best_params[name] = (low + high) / 2.0

    # =========================================================
    # 记录：本 pipeline 真正“参与优化”的参数集合（active_params 并集）
    # 用于最终写 .l、最终打印、最终保存
    # =========================================================
    optimized_keys = []
    for s in EXTRACTION_STAGES_IV_LONG:
        optimized_keys += list(s.get("active_params", []))
    optimized_keys = sorted(set(optimized_keys))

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
        try:
            pre = driver.run_stage(current_best_params, stage=stage_cfg, debug_align=True)
            if isinstance(pre, dict) and "align" in pre:
                print(f"    ✅ [AlignCheck] {pre['align']}")
            else:
                print("    ⚠️ [AlignCheck] run_stage 没返回 align 信息，请在 driver.run_stage 增加 align_ratio 输出。")
        except Exception as e:
            print(f"    ⚠️ [AlignCheck] run_stage(debug_align=True) 调用失败: {e}")
            print("    ⚠️ 你必须先保证：run_stage 能跑通且返回对齐信息。")

        # ✅ 预算修复：每轮 ask() 会生成多少点？
        # 兼容你不同版本的 agent：优先用 agent.total_batch，否则用 n_trust_regions*batch_size，否则用 4*BATCH_SIZE
        sims_per_loop = getattr(agent, "total_batch", None)
        if sims_per_loop is None:
            ntr = getattr(agent, "n_trust_regions", 4)
            bs = getattr(agent, "batch_size", BATCH_SIZE)
            sims_per_loop = int(ntr) * int(bs)

        n_loops = max(1, math.ceil(max_iters / sims_per_loop))
        pbar = tqdm(range(n_loops), desc=f"Optimizing {stage_name}")

        best_stage_loss = 1e30
        best_stage_rms = 100.0

        for _ in pbar:
            # A) Ask: 获取一批候选点 (Norm 空间)
            # 例如: shape=(8, dim)
            candidates_norm = agent.ask(x_center=center_norm)

            # 准备数据包，供多线程使用
            tasks = []
            for i in range(candidates_norm.shape[0]):
                # 反归一化为物理值
                cand_phys = denormalize_params(candidates_norm[i], active_names)
                # 打包参数
                tasks.append((cand_phys, current_best_params, driver, stage_cfg))

            # B) Eval Batch: 并行执行！
            batch_obj = []

            # 使用线程池并发运行
            # max_workers=8 表示同时起 8 个 HSPICE
            with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                results = list(executor.map(evaluate_one_candidate, tasks))

            # C) 处理结果
            for loss_val, rms_val, cand_phys in results:
                obj = -loss_val  # maximize obj
                batch_obj.append(obj)

                # 更新当前最优 (如果有更好的)
                if loss_val < best_stage_loss:
                    best_stage_loss = loss_val
                    best_stage_rms = rms_val
                    current_best_params.update(cand_phys)

                    # 实时刷新进度条后缀
                    pbar.set_postfix({
                        "Loss": f"{loss_val:.4f}",
                        "RMS": f"{rms_val:.2f}%"
                    })

            # D) Tell: 把这一批结果告诉 Agent
            batch_Y = torch.tensor(batch_obj, dtype=DTYPE, device=DEVICE).view(-1, 1)
            agent.tell(candidates_norm, batch_Y)

        # stage end
        print(f"    ✅ {stage_name} 完成 | Loss={best_stage_loss:.4f}, RMS={best_stage_rms:.2f}%")

        # =========================================================
        # ✅ Checkpoint：只保存 optimized_keys（避免“看起来像所有参数都参与了优化”的误解）
        # =========================================================
        ckpt_path = OUTPUT_DIR / f"best_params_{stage_name}.pt"
        torch.save({k: current_best_params[k] for k in optimized_keys}, ckpt_path)

        with open(OUTPUT_DIR / f"best_params_{stage_name}.txt", "w", encoding="utf-8") as f:
            for k in optimized_keys:
                f.write(f"{k} = {current_best_params[k]}\n")

    # =========================================================
    # ✅ 最终保存：写一个 .l，只替换“本 pipeline 优化过的参数集合”
    # =========================================================
    final_l_path = OUTPUT_DIR / "final_best_long_only.l"
    final_params_to_write = {k: current_best_params[k] for k in optimized_keys}
    save_model_card_from_template(
        template_path=MODEL_CARD_PATH,
        output_path=final_l_path,
        params_to_write=final_params_to_write
    )

    print("\n" + "=" * 60)
    print("🏆 >>> 全部流程结束！")
    print(f"    最终结果已保存至: {OUTPUT_DIR}")
    print("    - final_best_long_only.l (只写回本 pipeline 优化过的参数)")
    print("=" * 60)

    print("\n✅ Final Optimized Params (only keys used in this pipeline):")
    for k in optimized_keys:
        print(f"  {k}: {current_best_params[k]:.6g}")


if __name__ == "__main__":
    main()
