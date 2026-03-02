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
from config.turbo_settings import DTYPE
torch.set_default_dtype(DTYPE)
#torch.set_default_dtype(torch.float64) # 建议加上这句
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

    # 2. Debug 打印
    if "Stage_1_Short" in stage_cfg["name"] and threading.current_thread().name.endswith("_0"):
        vth_val = sim_params.get('vth0', 'Not Found')
        # print(f"    [DEBUG] Checking inheritance: vth0 = {vth_val}")

    # 3. 核心调用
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

    # 🚀 [修改1] 初始化: 既然BaseModel全都有，直接读入即可，不需要补0逻辑
    current_best_params = {}
    for name in PARAM_NAMES:
        if model_base.get(name) is not None:
            current_best_params[name] = model_base[name]
        # 如果BaseModel里没有，就让它空着，或者你可以选择给一个默认值
        # 这里我保持它不做额外操作，正如你要求的

    # ⬇️ 流水线顺序
    extraction_sequence = ['cv','iv_long', 'iv_short']
    # extraction_sequence = ['iv_short']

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
            max_iters = int(stage_cfg["max_iters"])

            print(f"\n>>> 🔄 Stage [{stage_idx + 1}/{len(stages)}]: {stage_name}")
            print(f"    - Active ({len(active_names)}): {active_names}")

            # =================================================================
            # 🚀 [修改2] 准备每一步的"热启动"向量 (Warm Start Vector)
            # 逻辑：从 current_best_params 中提取当前 Stage 需要的 active 参数。
            # 这些值包含了之前 Step 优化好的最新参数 + Base Model 的初始值。
            # =================================================================
            stage_initial_params = {}
            for name in active_names:
                if name in current_best_params:
                    stage_initial_params[name] = current_best_params[name]
                else:
                    # 极少情况：如果active_params里有，但BaseModel没定义的，给 Bounds 中点或0
                    # 但按你描述，BaseModel是全的，所以这里应该都有值
                    stage_initial_params[name] = 0.0

                    # 将这个"当前最好的组合"归一化，变成 [0, 1] 之间的向量，用于注入
            warm_start_norm = normalize_params(stage_initial_params, active_names)
            # print(f"    🔥 [Init] Warm Start Vector Prepared: {stage_initial_params}")

            # -----------------------------------------------------
            # 初始化 Agent
            # -----------------------------------------------------
            dim = len(active_names)
            bounds_tensor = torch.zeros((2, dim), dtype=DTYPE, device=DEVICE)
            bounds_tensor[1] = 1.0

            agent = HeterogeneousTurboAgent(
                bounds=bounds_tensor,
                active_param_names=active_names,
                n_trust_regions=2,
                batch_size=BATCH_SIZE
            )

            # 🚀 [修改3] 设置 Warmup 轮数
            # 5轮 * 8核 = 40个样本。在前40个样本期间，Agent会忽略中心，全范围撒点
            dim = len(active_names)
            bounds_tensor = torch.zeros((2, dim), dtype=DTYPE, device=DEVICE)
            bounds_tensor[1] = 1.0

            agent = HeterogeneousTurboAgent(
                bounds=bounds_tensor,
                active_param_names=active_names,
                n_trust_regions=2,
                batch_size=BATCH_SIZE
            )

            # 🚀 [修正] 不要覆盖 agent.warmup_n！让 Agent 自己决定。
            # N_WARMUP_ROUNDS = 5  <-- 删除
            # agent.warmup_n = BATCH_SIZE * N_WARMUP_ROUNDS <-- 删除

            # 如果你想看日志，从 Agent 里读出来算一下：
            real_rounds = math.ceil(agent.warmup_n / BATCH_SIZE)
            print(f"    🎲 [Config] Global Warmup (Sobol) for {real_rounds} rounds (Agent Decided).")

            sims_per_loop = BATCH_SIZE
            n_loops = max(1, math.ceil(max_iters / sims_per_loop))
            pbar = tqdm(range(n_loops), desc=f"Optimizing {stage_name}")

            best_stage_loss = 1e30
            best_stage_rms = 100.0

            # -----------------------------------------------------
            # 优化主循环
            # -----------------------------------------------------
            for loop_idx in pbar:

                # A) Ask: 向 Agent 要一批点
                # 🚀 [修改4] x_center=None
                # 因为前5轮是 Warmup，Agent会自动忽略None进行全局Sobol撒点
                candidates_norm = agent.ask(x_center=None)

                # 🚀 [修改5] 强行注入热启动点 (仅在第 0 轮)
                if loop_idx == 0:
                    # 将 Sobol 生成的第 1 个点，替换为我们准备好的热启动点
                    # 这样 Sobol 探索全范围 + 1个已知好点，共同竞争
                    candidates_norm[0] = warm_start_norm.view(-1)
                    print(f"       -> 💉 Injected Warm Start point into Batch 0")

                tasks = []
                for i in range(candidates_norm.shape[0]):
                    cand_phys = denormalize_params(candidates_norm[i], active_names)
                    # B) 组合参数
                    tasks.append((cand_phys, current_best_params, driver, stage_cfg))

                # C) 并行仿真 (这一段完全保留了你的逻辑)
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