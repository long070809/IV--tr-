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
import torch

try:
    torch.set_num_threads(multiprocessing.cpu_count())
    print(f"🚀 [System] PyTorch threads set to: {torch.get_num_threads()} (Full Speed Mode)")
except Exception as e:
    print(f"⚠️ [System] Failed to set threads: {e}")

sys.path.append(str(Path(__file__).resolve().parent))

from config.device_setup import (
    PARAM_BOUNDS_DICT,
    PARAM_NAMES,
    EXTRACTION_STAGES_IV_LONG,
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
    """
    将物理值转换为 [0, 1] 之间的值给 AI
    """
    vals = []
    for name in active_names:
        low, high = PARAM_BOUNDS[name]
        p_val = phys_dict.get(name, (low + high) / 2.0)
        # 归一化
        norm = (p_val - low) / (high - low + 1e-30)
        # 截断防止越界
        norm = max(0.0, min(1.0, norm))
        vals.append(norm)
    return torch.tensor([vals], dtype=DTYPE, device=DEVICE)


def denormalize_params(norm_tensor, active_names):
    """
    将 AI 给的 [0, 1] 转换回物理值
    """
    if not torch.is_tensor(norm_tensor):
        norm_tensor = torch.tensor(norm_tensor, dtype=DTYPE, device=DEVICE)
    # 这一步 .cpu() 很重要，防止显存数据直接转 numpy 报错
    norm_np = norm_tensor.detach().cpu().numpy().flatten()

    out = {}
    for i, name in enumerate(active_names):
        low, high = PARAM_BOUNDS[name]
        out[name] = float(low + norm_np[i] * (high - low))
    return out


# =========================================================
# Worker Function (并行仿真单元)
# =========================================================
def evaluate_one_candidate(args):
    """
    args: (cand_phys_dict, base_params, driver, stage_cfg)
    """
    cand_phys, base_params, driver, stage_cfg = args

    # 获取线程名用于 Debug
    t_name = threading.current_thread().name
    short_name = t_name.replace("ThreadPoolExecutor-0_", "T")

    # 组合参数：基础记忆 (base_params) + 当前 AI 尝试的参数 (cand_phys)
    sim_params = base_params.copy()
    sim_params.update(cand_phys)

    # 记录开始时间
    start_time = time.time()
    # print(f"  >>> [{short_name}] Start Sim") # 如果嫌刷屏可以注释掉

    # --- 核心调用 ---
    # debug_align=False 防止多线程写文件冲突
    result = driver.run_stage(sim_params, stage=stage_cfg, debug_align=False)
    # ---------------

    duration = time.time() - start_time
    loss_val = float(result["loss"])
    rms_val = float(result.get("rms", 100.0))

    # print(f"  <<< [{short_name}] Done. Loss={loss_val:.2f} (Time: {duration:.2f}s)")

    return loss_val, rms_val, cand_phys


def main():
    print("=" * 60)
    print(">>> [Main] BSIM Parameter Extraction Pipeline Start")
    print(f"    DEVICE: {DEVICE}")
    print(f"    WORKERS: {MAX_WORKERS}")
    print("=" * 60 + "\n")

    # 1) 数据与驱动
    dm = DataManager()
    dm.load_all_data()
    if hasattr(dm, "build_iv_splits_12"):
        dm.build_iv_splits_12(export_csv=False)
    driver = SpiceDriver(dm)

    # =========================================================
    # 2) 初始化全局参数池 (Global Memory)
    #    逻辑：这里只负责加载 "和当前阶段无关" 的参数初始值 (Inactive Params)
    #    这些值通常是常数 (如 tox, xl)，在后续阶段通常不会变，所以读 .l 是对的
    # =========================================================
    model_base = load_params_from_model_card(MODEL_CARD_PATH, PARAM_NAMES) #这里是否为一个text
    current_best_params = {}

    for name in PARAM_NAMES:
        if model_base.get(name) is not None:
            current_best_params[name] = model_base[name] #当前最优就是这个模型卡里面的参数
        else:
            low, high = PARAM_BOUNDS[name]
            current_best_params[name] = (low + high) / 2.0

    # 记录哪些参数已经被优化过了
    optimized_keys_history = [] #这里是一个列表

    # =========================================================
    # 3) 分阶段优化循环
    # =========================================================
    for stage_idx, stage_cfg in enumerate(EXTRACTION_STAGES_IV_LONG):
        stage_name = stage_cfg["name"]
        active_names = stage_cfg["active_params"]
        target_curves = stage_cfg["target_curves"]
        max_iters = int(stage_cfg["max_iters"])

        optimized_keys_history.extend(active_names)

        print(f"\n>>> 🚀 Stage [{stage_idx + 1}/{len(EXTRACTION_STAGES_IV_LONG)}]: {stage_name}")
        print(f"    - Active ({len(active_names)}): {active_names}")

        # -----------------------------------------------------
        # ✅ [核心策略] 阶段性参数复位 (Reset Logic)
        # -----------------------------------------------------
        # 1. 继承：首先，拷贝一份“截止目前最好的参数”
        #    这包含了之前阶段 (Stage 1, 2...) 优化好的结果
        stage_center_params = current_best_params.copy()

        # 2. 判断：是“探索阶段”还是“微调阶段”？
        is_polish_stage = "Polish" in stage_name or "Global" in stage_name

        if is_polish_stage:
            # A. 如果是 Global Polish：保留之前优化好的值作为起点！
            #    绝对不能重置为中点，否则之前的努力全白费了
            print(f"    ℹ️ [Init] Global Polish Detected: Keeping previous best values as Warm Center.")
        else:
            # B. 如果是普通 Stage (Step 1/2/3)：强制重置为中点！
            #    这样保证 AI 不受 .l 文件里初始值的干扰，从正中心开始探索
            print(f"    🔄 [Init] Resetting active params to MIDPOINT for unbiased search...")
            for name in active_names:
                low, high = PARAM_BOUNDS[name]
                mid = low + (high - low) / 3.0
                stage_center_params[name] = mid

        # 3. 计算 Warm Center (归一化)
        #    如果是普通 Stage，active_names 对应的 norm 值现在全是 0.500
        center_norm = normalize_params(stage_center_params, active_names)
        print(f"    🔥 Warm Center (Norm): {[f'{x:.2f}' for x in center_norm[0].tolist()]}")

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
            # A) Ask: 从 Warm Center 开始
            candidates_norm = agent.ask(x_center=center_norm) #agent里面的调用

            tasks = []
            for i in range(candidates_norm.shape[0]):
                cand_phys = denormalize_params(candidates_norm[i], active_names)

                # B) 组合参数:
                #    base = current_best_params (包含 Inactive 的最佳值)
                #    update = cand_phys (当前 Active 的尝试值，覆盖掉 base 里的值)
                #    这样就实现了：Inactive 用旧的，Active 用新的
                tasks.append((cand_phys, current_best_params, driver, stage_cfg))

            # C) 并行仿真
            batch_obj = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                results = list(executor.map(evaluate_one_candidate, tasks)) # 这个函数里面调用了多线程的driver

            # D) 处理结果
            for loss_val, rms_val, cand_phys in results:
                obj = -loss_val
                batch_obj.append(obj)

                if loss_val < best_stage_loss:
                    best_stage_loss = loss_val
                    best_stage_rms = rms_val
                    # 更新全局记忆
                    current_best_params.update(cand_phys)

                    pbar.set_postfix({"Loss": f"{loss_val:.4f}"})

            # E) Tell
            batch_Y = torch.tensor(batch_obj, dtype=DTYPE, device=DEVICE).view(-1, 1)
            agent.tell(candidates_norm, batch_Y)

        print(f"    ✅ {stage_name} Finished | Best Loss={best_stage_loss:.4f}")

        # -----------------------------------------------------
        # 阶段存档：生成中间 .l 文件
        # -----------------------------------------------------
        # 这里的 current_best_params 已经是混合体了：
        # 1. Inactive: 保持原样 (或上一阶段的值)
        # 2. Active:   变成了刚刚优化出来的最佳值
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