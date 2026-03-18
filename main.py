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
# torch.set_default_dtype(torch.float64) # 建议加上这句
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
# helper 3) 归一化与反归一化 (🚀 [新增] 兼容传入 dynamic_bounds)
# =========================================================
def normalize_params(phys_dict, active_names, bounds_dict):
    vals = []
    for name in active_names:
        low, high = bounds_dict[name]
        p_val = phys_dict.get(name, (low + high) / 2.0)
        norm = (p_val - low) / (high - low + 1e-30)
        norm = max(0.0, min(1.0, norm))
        vals.append(norm)
    return torch.tensor([vals], dtype=DTYPE, device=DEVICE)

'''
def denormalize_params(norm_tensor, active_names, bounds_dict):
    if not torch.is_tensor(norm_tensor):
        norm_tensor = torch.tensor(norm_tensor, dtype=DTYPE, device=DEVICE)
    norm_np = norm_tensor.detach().cpu().numpy().flatten()

    out = {}
    for i, name in enumerate(active_names):
        low, high = bounds_dict[name]
        out[name] = float(low + norm_np[i] * (high - low))
    return out
'''

# 🚀 [新增] 告诉算法，哪些参数需要用“对数空间”去探索？
# 把那些跨越了 3 个数量级以上，或者你觉得需要极高精度的参数名字写进来
LOG_SCALE_PARAMS = ["rdsw"]  # 根据你的 device_setup 里的名字修改


def denormalize_params(norm_tensor, active_names, bounds_dict):
    """
    将 [0, 1] 的归一化空间映射回真实的物理空间
    加入了对数映射 (Log-Scale Mapping) 破局机制
    """
    norm_np = norm_tensor.detach().cpu().numpy().flatten()
    out = {}

    for i, name in enumerate(active_names):
        low, high = bounds_dict[name]

        # 判断当前参数是否在我们的对数白名单里
        if name.lower() in [p.lower() for p in LOG_SCALE_PARAMS]:
            # 💡 【对数空间映射】
            # 安全防护：强行防止 low 为 0 或负数导致 log 崩溃
            safe_low = max(low, 1e-10)
            safe_high = max(high, 1e-9)

            log_low = np.log10(safe_low)
            log_high = np.log10(safe_high)

            # 在 log 空间做线性插值
            mapped_log_val = log_low + norm_np[i] * (log_high - log_low)
            # 还原回物理空间
            out[name] = float(10 ** mapped_log_val)

        else:
            # 💡 【传统线性映射】(适用于 vth0, dwg 等变化范围较小的参数)
            out[name] = float(low + norm_np[i] * (high - low))

    return out


# =========================================================
# 🚀 [新增] helper 4: 空间重映射 (Remapping)
# =========================================================
def remap_agent_memory(agent, active_names, old_bounds, new_bounds):
    if agent.train_X.shape[0] > 0:
        phys_X = []
        for i in range(agent.train_X.shape[0]):
            phys_dict = denormalize_params(agent.train_X[i], active_names, old_bounds)
            phys_X.append(phys_dict)

        new_norm_X = []
        for phys_dict in phys_X:
            new_norm = normalize_params(phys_dict, active_names, new_bounds)
            new_norm_X.append(new_norm)

        agent.train_X = torch.cat(new_norm_X, dim=0)

    for tr in agent.trust_regions:
        if tr.center is not None:
            phys_center = denormalize_params(tr.center, active_names, old_bounds)
            new_center = normalize_params(phys_center, active_names, new_bounds)
            tr.center = new_center.view(-1)


# =========================================================
# Worker Function
# =========================================================
def evaluate_one_candidate(args):
    """
    args: (cand_phys_dict, base_params, driver, stage_cfg, dynamic_bounds)
    """
    # 🚀 [微调] 接收 dynamic_bounds
    cand_phys, base_params, driver, stage_cfg, dynamic_bounds = args

    # 1. 组合参数：基础记忆 (base_params) + 当前 AI 尝试的参数 (cand_phys)
    sim_params = base_params.copy()
    sim_params.update(cand_phys)

    # 2. Debug 打印
    if "Stage_1_Short" in stage_cfg["name"] and threading.current_thread().name.endswith("_0"):
        vth_val = sim_params.get('vth0', 'Not Found')
        # print(f"    [DEBUG] Checking inheritance: vth0 = {vth_val}")

    # 3. 核心调用 (🚀 [微调] 将 dynamic_bounds 传给 driver)
    start_time = time.time()
    result = driver.run_stage(sim_params, stage=stage_cfg, dynamic_bounds=dynamic_bounds, debug_align=False)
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
    dm.export_debug_data()
    if hasattr(dm, "build_iv_splits_12"):
        dm.build_iv_splits_12(export_csv=False)
    driver = SpiceDriver(dm)

    # 2) 初始化全局参数池
    model_base = load_params_from_model_card(MODEL_CARD_PATH, PARAM_NAMES)

    # [修改1] 初始化: 既然BaseModel全都有，直接读入即可，不需要补0逻辑
    current_best_params = {}
    for name in PARAM_NAMES:
        if model_base.get(name) is not None:
            current_best_params[name] = model_base[name]

    # ⬇️ 流水线顺序
    extraction_sequence = ['cv', 'iv_long', 'iv_short']
    # extraction_sequence = ['iv_short']
    try:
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
                # 🚀 [新增] 每阶段初始化动态边界和贴边计数器
                # =================================================================
                dynamic_bounds = {name: list(PARAM_BOUNDS[name]) for name in active_names}
                boundary_hit_counter = {name: 0 for name in active_names}

                # =================================================================
                # 准备每一步的"热启动"向量 (Warm Start Vector)
                # =================================================================
                stage_initial_params = {}
                for name in active_names:
                    if name in current_best_params:
                        stage_initial_params[name] = current_best_params[name]
                    else:
                        stage_initial_params[name] = 0.0

                # 🚀 [微调] 传入 dynamic_bounds
                warm_start_norm = normalize_params(stage_initial_params, active_names, dynamic_bounds)

                # -----------------------------------------------------
                # 初始化 Agent
                # -----------------------------------------------------
                dim = len(active_names)
                bounds_tensor = torch.zeros((2, dim), dtype=DTYPE, device=DEVICE)
                bounds_tensor[1] = 1.0

                agent = HeterogeneousTurboAgent(
                    bounds=bounds_tensor,
                    active_param_names=active_names,
                    n_trust_regions=1,
                    batch_size=BATCH_SIZE
                )

                # 设置 Warmup 轮数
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
                    candidates_norm = agent.ask(x_center=None)

                    # 强行注入热启动点 (仅在第 0 轮)
                    if loop_idx == 0:
                        candidates_norm[0] = warm_start_norm.view(-1)
                        print(f"       -> 💉 Injected Warm Start point into Batch 0")

                    tasks = []
                    for i in range(candidates_norm.shape[0]):
                        # 🚀 [微调] 传入 dynamic_bounds
                        cand_phys = denormalize_params(candidates_norm[i], active_names, dynamic_bounds)
                        # 🚀 [微调] 将 dynamic_bounds 塞进 tasks 里
                        tasks.append((cand_phys, current_best_params, driver, stage_cfg, dynamic_bounds))

                    # C) 并行仿真 (这一段完全保留了你的逻辑)
                    batch_obj = []
                    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                        results = list(executor.map(evaluate_one_candidate, tasks))

                    # D) 处理结果
                    for loss_val, rms_val, cand_phys in results:
                        obj = -loss_val
                        batch_obj.append(obj)

                        if loss_val < best_stage_loss:
                            best_stage_loss = loss_val
                            best_stage_rms = rms_val
                            current_best_params.update(cand_phys)
                            pbar.set_postfix({"Loss": f"{loss_val:.4f}"})

                    # E) Tell
                    batch_Y = torch.tensor(batch_obj, dtype=DTYPE, device=DEVICE).view(-1, 1)
                    agent.tell(candidates_norm, batch_Y)

                    # =================================================================
                    # 🚀 [新增算法创新区] 边界感知的自适应可行域扩展机制
                    # =================================================================
                    expanded_any = False
                    old_bounds = {k: list(v) for k, v in dynamic_bounds.items()}

                    for name in active_names:
                        val = current_best_params[name]
                        lo, hi = dynamic_bounds[name]
                        span = hi - lo

                        # 判定是否“贴边”：距离边界不足 2%
                        hit_lower = (val <= lo + 0.02 * span)
                        hit_upper = (val >= hi - 0.02 * span)

                        if hit_lower or hit_upper:
                            boundary_hit_counter[name] += 1
                        else:
                            boundary_hit_counter[name] = 0

                        # 连续 2 轮贴边，判定原边界属于“人工偏见”，触发扩展！
                        if boundary_hit_counter[name] >= 40:
                            expanded_any = True
                            if hit_lower:
                                new_lo = lo - 0.2 * span  # 向外扩 30%
                                if lo >= 0 and new_lo < 0: new_lo = 1e-12  # 保护物理非负数
                                dynamic_bounds[name][0] = new_lo
                                # ⚠️ 这里用你的原有print风格输出，不破坏你的控制台美感
                                print(f"\n    🌌 [Boundary Expanded] {name} Hit Lower Bound! Expanding to {new_lo:.3e}")
                            elif hit_upper:
                                new_hi = hi + 0.01 * span
                                dynamic_bounds[name][1] = new_hi
                                print(f"\n    🌌 [Boundary Expanded] {name} Hit Upper Bound! Expanding to {new_hi:.3e}")

                            boundary_hit_counter[name] = 0

                    # 若发生扩张，立刻对 Agent 实行空间重映射
                    if expanded_any:
                        print("    🔄 [Re-normalization] Remapping agent's memory to new boundary space...")
                        remap_agent_memory(agent, active_names, old_bounds, dynamic_bounds)
                        agent.model = None  # 清空GP模型，强迫下一轮重新拟合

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

    except KeyboardInterrupt:
        print("\n" + "!" * 60)
        print("🛑 [INTERRUPT] 检测到手动暂停/终止 (Ctrl+C)！")
        print("    ⚠️ 正在中止后续仿真任务...")
        print("    💾 正在为你打包保存目前为止找到的最佳参数集...")

        emergency_l_path = OUTPUT_DIR / "emergency_saved_best_model.l"
        try:
            save_model_card_from_template(MODEL_CARD_PATH, emergency_l_path, current_best_params)
            print(f"    ✅ 紧急存档成功！文件位置: {emergency_l_path}")
        except Exception as e:
            print(f"    ❌ 紧急存档失败: {e}")

        print("!" * 60 + "\n")
        sys.exit(0)  # 安全退出程序

if __name__ == "__main__":
    main()