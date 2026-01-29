# -*- coding: utf-8 -*-
import os
import time
import threading
import torch
from tqdm import tqdm
from pathlib import Path
import sys
import math
import re
import concurrent.futures
import multiprocessing

# ✅ 1. 导入 PyTorch 后立即设置线程数 (防止 CPU 争抢)
try:
    torch.set_num_threads(multiprocessing.cpu_count())
    print(f"🚀 [System] PyTorch threads set to: {torch.get_num_threads()} (Full Speed Mode)")
except Exception as e:
    print(f"⚠️ [System] Failed to set threads: {e}")

sys.path.append(str(Path(__file__).resolve().parent))

from config.device_setup import (
    PARAM_BOUNDS_DICT,
    PARAM_NAMES,
    PIPELINES,
)
from config.turbo_settings import DEVICE, DTYPE, BATCH_SIZE, MODEL_CARD_PATH, MAX_WORKERS

from data.data_manager import DataManager
from spice.spice_driver import SpiceDriver
from optimizer.turbo_agent import HeterogeneousTurboAgent

PARAM_BOUNDS = PARAM_BOUNDS_DICT

OUTPUT_DIR = Path("./extraction_results")
OUTPUT_DIR.mkdir(exist_ok=True)


# =========================================================
# helper 1) 从模板 .l 读出标称参数
# =========================================================
def load_params_from_model_card(model_card_path, param_names):
    path = Path(model_card_path)
    if not path.exists():
        print(f"⚠️ [ModelCard] 模板不存在: {path}")
        return {name: None for name in param_names}

    text = path.read_text(encoding="utf-8", errors="ignore")
    out = {}
    for name in param_names:
        pat = re.compile(
            rf"(?:^|\s|\+)\s*{re.escape(name)}\s*=\s*([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)",
            re.IGNORECASE
        )
        m = pat.search(text)
        out[name] = float(m.group(1)) if m else None
    return out


# =========================================================
# helper 2) 写回模型卡
# =========================================================
def save_model_card_from_template(template_path, output_path, params_to_write):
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
    print(f"    💾 Saved .l file: {Path(output_path).name} (Updated {replaced} params)")


# =========================================================
# helper 3) 归一化与反归一化
# =========================================================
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


# =========================================================
# Worker Function
# =========================================================
def evaluate_one_candidate(args):
    """
    args: (cand_phys_dict, base_params, driver, stage_cfg)
    """
    cand_phys, base_params, driver, stage_cfg = args

    # 1. 组合参数：基础记忆 (base_params) + 当前 AI 尝试的参数 (cand_phys)
    sim_params = base_params.copy()
    sim_params.update(cand_phys)

    # 2. Debug 打印 (只在特定条件下触发，防止刷屏)
    # 检查长沟道参数是否被正确继承
    if "Stage_1_Short" in stage_cfg["name"] and threading.current_thread().name.endswith("_0"):
        # 检查一个应该被锁定的长沟道参数 (vth0)
        vth_val = sim_params.get('vth0', 'Not Found')
        # print(f"    [DEBUG] Checking inheritance: vth0 = {vth_val}")

    # 3. 核心调用
    # ⚠️ 注意：这里务必确保 Driver 只写入 sim_params 里的参数，不要自己去读 device_setup 里的默认值！
    start_time = time.time()
    result = driver.run_stage(sim_params, stage=stage_cfg, debug_align=False)  # 正常跑可以关掉 debug_align
    duration = time.time() - start_time

    loss_val = float(result["loss"])
    rms_val = float(result.get("rms", 100.0))

    return loss_val, rms_val, cand_phys


def main():
    print("=" * 60)
    print(">>> [Main] BSIM Parameter Extraction Pipeline Start")
    print(f"    DEVICE: {DEVICE}")
    print(f"    WORKERS: {MAX_WORKERS}")
    # 打印当前使用的 Base Model，确保是你练好的长沟道模型
    print(f"    BASE MODEL: {MODEL_CARD_PATH}")
    print("=" * 60 + "\n")

    # 1) 数据与驱动
    dm = DataManager()
    dm.load_all_data()
    if hasattr(dm, "build_iv_splits_12"):
        dm.build_iv_splits_12(export_csv=False)
    driver = SpiceDriver(dm)

    # 2) 初始化全局参数池
    model_base = load_params_from_model_card(MODEL_CARD_PATH, PARAM_NAMES)

    # current_best_params 永远存储"截止目前最准的参数集"
    current_best_params = {}

    # 🚀 [核心修复 1] 初始化逻辑升级
    # 目标：从 .l 文件里有的就用 .l 的；没有的默认为 0 (安全值)，而不是中点 (危险值)！
    for name in PARAM_NAMES:
        if model_base.get(name) is not None:
            current_best_params[name] = model_base[name]
        else:
            # ⚠️ 之前这里是设为 (low+high)/2，这会导致 lpe0 等参数在没被激活时就变成非零值，干扰仿真。
            # 现在改为 0.0 (或者物理上的无影响值)
            current_best_params[name] = 0.0

    # ⬇️ [修改 2] 定义要执行的任务流水线顺序
    # 如果你已经有了长沟道模型，这里可以直接跑 ['iv_short']
    #extraction_sequence = ['iv_short']
    extraction_sequence = ['iv_long', 'iv_short']

    for pipeline_key in extraction_sequence:
        print(f"\n{'=' * 60}")
        print(f"🚀 START PIPELINE: {pipeline_key.upper()}")
        print(f"{'=' * 60}")

        stages = PIPELINES.get(pipeline_key)
        if not stages:
            print(f"⚠️ Warning: Pipeline {pipeline_key} not found in device_setup.py")
            continue

        # -----------------------------------------------------
        # 3) 分阶段优化循环 (Stage Loop)
        # -----------------------------------------------------
        for stage_idx, stage_cfg in enumerate(stages):
            stage_name = stage_cfg["name"]
            active_names = stage_cfg["active_params"]
            target_curves = stage_cfg["target_curves"]
            max_iters = int(stage_cfg["max_iters"])

            print(f"\n>>> 🔄 Stage [{stage_idx + 1}/{len(stages)}]: {stage_name}")
            print(f"    - Active ({len(active_names)}): {active_names}")

            # -----------------------------------------------------
            # 参数复位与中心点计算
            # -----------------------------------------------------
            stage_center_params = current_best_params.copy()

            # 判断是否是微调阶段
            is_polish_stage = "Polish" in stage_name or "Global" in stage_name

            if is_polish_stage:
                print(f"    ℹ️ [Init] Global Polish: Keeping previous best values.")
            else:
                # 普通阶段：重置 Active 参数到中点
                print(f"    🔄 [Init] Resetting active params to MIDPOINT...")
                correction_prefixes = ["dvt", "lpe", "eta", "cdsc", "lint", "wint", "k1w", "k1l", "rdsw", "prwg"]

                # 🚀🚀🚀 [核心修复 2] 加上了之前漏掉的循环！
                # 必须遍历 active_names，否则会用到残留的 name 变量 (比如 pu0)
                for name in active_names:

                    # 安全检查
                    if name not in PARAM_BOUNDS:
                        continue

                    low, high = PARAM_BOUNDS[name]

                    # 智能初始化：修正项从 0 开始，主物理量从中点开始
                    if any(name.startswith(pre) for pre in correction_prefixes):
                        # 从下界 + 0.05% 处开始 (接近 0)
                        start_val = low + (high - low) * 0.0005
                        print(f"       -> {name}: Soft Start (Near Zero) = {start_val:.4g}")
                    else:
                        # 普通参数维持中点
                        start_val = low + (high - low) / 3.0
                        print(f"       -> {name}: Midpoint Start = {start_val:.4g}")

                    stage_center_params[name] = start_val

            center_norm = normalize_params(stage_center_params, active_names)

            # -----------------------------------------------------
            # 初始化 Agent
            # -----------------------------------------------------
            dim = len(active_names)
            bounds_tensor = torch.zeros((2, dim), dtype=DTYPE, device=DEVICE)
            bounds_tensor[1] = 1.0

            agent = HeterogeneousTurboAgent(
                bounds=bounds_tensor,
                active_param_names=active_names,
                n_trust_regions=4,
                batch_size=BATCH_SIZE
            )

            # 预算
            sims_per_loop = getattr(agent, "total_batch", 4 * BATCH_SIZE)
            n_loops = max(1, math.ceil(max_iters / sims_per_loop))
            pbar = tqdm(range(n_loops), desc=f"Optimizing {stage_name}")

            best_stage_loss = 1e30
            best_stage_rms = 100.0

            # -----------------------------------------------------
            # 优化主循环
            # -----------------------------------------------------
            for _ in pbar:
                # A) Ask
                candidates_norm = agent.ask(x_center=center_norm)

                tasks = []
                for i in range(candidates_norm.shape[0]):
                    cand_phys = denormalize_params(candidates_norm[i], active_names)
                    # B) 组合参数
                    tasks.append((cand_phys, current_best_params, driver, stage_cfg))

                # C) 并行仿真
                batch_obj = []
                with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                    results = list(executor.map(evaluate_one_candidate, tasks))

                # D) 处理结果
                for loss_val, rms_val, cand_phys in results:
                    # ⚠️ 必须是负的 loss
                    obj = -loss_val
                    batch_obj.append(obj)

                    if loss_val < best_stage_loss:
                        best_stage_loss = loss_val
                        best_stage_rms = rms_val
                        # 实时更新全局记忆
                        current_best_params.update(cand_phys)
                        pbar.set_postfix({"Loss": f"{loss_val:.4f}"})

                # E) Tell
                batch_Y = torch.tensor(batch_obj, dtype=DTYPE, device=DEVICE).view(-1, 1)
                agent.tell(candidates_norm, batch_Y)

            print(f"    ✅ {stage_name} Finished | Best Loss={best_stage_loss:.4f}")

            # -----------------------------------------------------
            # 阶段存档
            # -----------------------------------------------------
            stage_l_path = OUTPUT_DIR / f"model_after_{stage_name}.l"
            save_model_card_from_template(
                template_path=MODEL_CARD_PATH,
                output_path=stage_l_path,
                params_to_write=current_best_params
            )

    # 最终保存
    final_l_path = OUTPUT_DIR / "final_best_model.l"
    save_model_card_from_template(MODEL_CARD_PATH, final_l_path, current_best_params)
    print(f"\n🏆 Done! Final model: {final_l_path}")


if __name__ == "__main__":
    main()