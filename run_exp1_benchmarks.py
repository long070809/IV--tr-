# -*- coding: utf-8 -*-
import os
import time
import pandas as pd
import torch
import numpy as np
import concurrent.futures
from pathlib import Path
import json
import re
import threading

# ==============================================================================
# 🎯 [核心实验控制台] 线程、并发与预算设置
# ==============================================================================
# ⚠️ 注意：为了确保实验的公平性和并发效率，TuRBO 的 BATCH_SIZE 必须与 MAX_WORKERS 保持一致，
# 且必须能被 TuRBO 的 TR 数量（如 TuRBO-2 的 2）整除！
MAX_WORKERS =8  # 🚀 并发线程数 (你的 CPU 物理/逻辑核数，当前设为 8)
BATCH_SIZE = 8  # TuRBO 和 BO 每一轮吐出的候选点数量 (与线程数对齐)

MAX_ITERATIONS = 100 # 🏆 [重构] 算法迭代轮次 (不再是评估次数)。
# 比如: 40 轮 * 8 并发 = 320 次 SPICE 仿真
#ALGORITHMS = ["Standard_BO", "GA", "TuRBO-1"]
ALGORITHMS = ["Standard_BO"]  # 先测 BO，再测 GA，最后 TuRBO 惊艳登场
SEEDS = [10]  # 测试种子
#TARGET_PIPELINE = "iv_short"
TARGET_PIPELINE = "ultimate_36D"
TARGET_STAGE_IDX = 0
# ==============================================================================

from config.turbo_settings import DEVICE, DTYPE, MODEL_CARD_PATH
from config.device_setup import PARAM_NAMES, PIPELINES, PARAM_BOUNDS_DICT
from data.data_manager import DataManager
from spice.spice_driver import SpiceDriver
from optimizer.turbo_agent import HeterogeneousTurboAgent

# 导入基准算法
from optimizer.baselines import run_ga, run_standard_bo


# ================= 工具函数 =================
def load_params_from_model_card(model_card_path, param_names):
    path = Path(model_card_path)
    text = path.read_text(encoding="utf-8", errors="ignore")
    out = {}
    for name in param_names:
        pat = re.compile(rf"(?:^|\s|\+)\s*{re.escape(name)}\s*=\s*([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)", re.IGNORECASE)
        m = pat.search(text)
        out[name] = float(m.group(1)) if m else None
    return out
# =========================================================
# 补充：归一化函数 (用于热启动，将物理值映射到 [0, 1])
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

# 🚀 [新增] 告诉算法，哪些参数需要用“对数空间”去探索？
# 把那些跨越了 3 个数量级以上，或者你觉得需要极高精度的参数名字写进来
LOG_SCALE_PARAMS = ["rdsw"]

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


def export_best_params_to_l_file(template_l_path, output_l_path, best_params_dict):
    with open(template_l_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()
    for param_name, opt_val in best_params_dict.items():
        pattern = re.compile(
            rf"(^|\s|\+)(\s*{re.escape(param_name)}\s*=\s*)([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)",
            re.IGNORECASE
        )
        content = pattern.sub(rf"\g<1>\g<2>{opt_val:.6e}", content)
    with open(output_l_path, "w", encoding="utf-8") as f:
        f.write(content)


# ================= SPICE 评估追踪器 (按【轮次】和【时间】追踪) =================
# ================= SPICE 评估追踪器 (解耦优化目标与评估指标) =================
# ================= SPICE 评估追踪器 (解耦优化目标与评估指标 + 全局参数继承) =================
class IterationTracker:
    def __init__(self, driver, base_params, stage_cfg, dynamic_bounds, max_iters):
        self.driver = driver
        self.base_params = base_params
        self.stage_cfg = stage_cfg
        self.dynamic_bounds = dynamic_bounds

        self.max_iters = max_iters
        self.current_iter = 0
        self.evals_in_current_iter = 0

        # 🚀 [核心修改] 分离两个指标
        self.best_opt_loss = float('inf')
        self.best_real_mse = float('inf')

        # 🚀 [区别三：参数继承] 维护一个全局最优基准池，随着优化的进行不断进化
        self.current_best_params = base_params.copy()
        self.best_params = None
        self.history = []

        self.start_time = time.time()
        self.lock = threading.Lock()

    def _evaluate_single(self, norm_array):
        if self.current_iter >= self.max_iters: raise RuntimeError("Max iterations reached.")

        norm_tensor = torch.tensor(norm_array, dtype=DTYPE, device=DEVICE)
        cand_phys = denormalize_params(norm_tensor, self.stage_cfg["active_params"], self.dynamic_bounds)

        # 🚀 [区别三：参数继承] 每次仿真不是基于死的 base_params，而是基于目前找到的最好参数
        sim_params = self.current_best_params.copy()
        sim_params.update(cand_phys)

        res = self.driver.run_stage(sim_params, stage=self.stage_cfg, dynamic_bounds=self.dynamic_bounds,
                                    debug_align=False)

        opt_loss = float(res["loss"])
        real_mse = float(res.get("rms", opt_loss))

        with self.lock:
            if opt_loss < self.best_opt_loss:
                self.best_opt_loss = opt_loss
                self.best_real_mse = real_mse
                self.best_params = cand_phys.copy()
                # 🚀 [区别三：参数继承] 只要找到了更好的点，立刻更新全局最优基因库
                self.current_best_params.update(cand_phys)

            self.evals_in_current_iter += 1
            if self.evals_in_current_iter >= BATCH_SIZE:
                self.current_iter += 1
                elapsed = time.time() - self.start_time
                self.history.append((self.current_iter, self.best_real_mse, self.best_opt_loss, elapsed))
                self.evals_in_current_iter = 0
                print(
                    f" 📊 [Tracker] Iteration: {self.current_iter}/{self.max_iters} | Real MSE: {self.best_real_mse:.4f}% (Opt Loss: {self.best_opt_loss:.1f})")
        return opt_loss

    def _evaluate_batch(self, norm_tensor_batch):
        if self.current_iter >= self.max_iters: raise RuntimeError("Max iterations reached.")

        batch_size = norm_tensor_batch.shape[0]
        active_names = self.stage_cfg["active_params"]

        tasks = []
        phys_list = []
        for i in range(batch_size):
            p = denormalize_params(norm_tensor_batch[i], active_names, self.dynamic_bounds)
            phys_list.append(p)

            # 🚀 [区别三：参数继承] 基于进化的 current_best_params 进行拼接
            full_p = self.current_best_params.copy()
            full_p.update(p)
            tasks.append(full_p)

        opt_losses = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [executor.submit(self.driver.run_stage, t, self.stage_cfg, self.dynamic_bounds, False) for t in
                       tasks]
            for i, fut in enumerate(futures):
                res = fut.result()
                opt_l = float(res["loss"])
                real_m = float(res.get("rms", opt_l))
                opt_losses.append(opt_l)

                with self.lock:
                    if opt_l < self.best_opt_loss:
                        self.best_opt_loss = opt_l
                        self.best_real_mse = real_m
                        self.best_params = phys_list[i].copy()
                        # 🚀 [区别三：参数继承] 更新全局最优基因库
                        self.current_best_params.update(phys_list[i])

        with self.lock:
            self.current_iter += 1
            elapsed = time.time() - self.start_time
            self.history.append((self.current_iter, self.best_real_mse, self.best_opt_loss, elapsed))
            print(
                f"      📊 [Tracker] Iteration: {self.current_iter}/{self.max_iters} | Real MSE: {self.best_real_mse:.4f}% (Opt Loss: {self.best_opt_loss:.1f})")

        return torch.tensor([-l for l in opt_losses], dtype=DTYPE, device=DEVICE).view(-1, 1)

# ================= 主实验函数 =================
# ================= 主实验函数 =================
# ================= 主实验函数 =================
def run_experiment():
    print("=" * 70)
    print(f"🔬 [Benchmark] Phase-Aware TuRBO vs. Baselines")
    print(f"⚙️ Config: {MAX_WORKERS} Threads | BatchSize={BATCH_SIZE} | Iters={MAX_ITERATIONS}")
    print("=" * 70)

    dm = DataManager()
    dm.load_all_data()
    if hasattr(dm, "build_iv_splits_12"): dm.build_iv_splits_12(export_csv=False)
    driver = SpiceDriver(dm)

    model_base = load_params_from_model_card(MODEL_CARD_PATH, PARAM_NAMES)
    base_params = {k: v for k, v in model_base.items() if v is not None}
    stage_cfg = PIPELINES[TARGET_PIPELINE][TARGET_STAGE_IDX]
    active_names = stage_cfg["active_params"]
    dynamic_bounds = {name: list(PARAM_BOUNDS_DICT[name]) for name in active_names}
    dim = len(active_names)

    # 🚀 [区别一：热启动准备] 计算标称参数的归一化坐标
    stage_initial_params = {}
    for name in active_names:
        stage_initial_params[name] = base_params.get(name, 0.0)
    warm_start_norm = normalize_params(stage_initial_params, active_names, dynamic_bounds)

    out_dir = Path("./extraction_results")
    out_dir.mkdir(exist_ok=True)
    final_csv = out_dir / f"Iteration_Time_Benchmark_{dim}D.csv"
    all_results_list = []

    for algo in ALGORITHMS:
        for seed in SEEDS:
            print(f"\n▶️ Running {algo} | Seed: {seed} | Dim: {dim}")
            tracker = IterationTracker(driver, base_params, stage_cfg, dynamic_bounds, MAX_ITERATIONS)

            try:
                if algo == "GA":
                    run_ga(tracker._evaluate_single, dim, MAX_ITERATIONS * BATCH_SIZE, seed)

                elif algo == "Standard_BO":
                    run_standard_bo(tracker._evaluate_batch, dim, MAX_ITERATIONS * BATCH_SIZE, BATCH_SIZE, seed)

                elif algo.startswith("TuRBO"):
                    n_tr = int(algo.split("-")[1])
                    bounds_t = torch.zeros((2, dim), dtype=DTYPE, device=DEVICE)
                    bounds_t[1] = 1.0
                    agent = HeterogeneousTurboAgent(bounds=bounds_t, active_param_names=active_names,
                                                    n_trust_regions=n_tr, batch_size=BATCH_SIZE, seed=seed)

                    loop_idx = 0
                    while tracker.current_iter < MAX_ITERATIONS:
                        c = agent.ask()

                        # 🚀 [区别一：热启动注入] 第 0 轮强制将第 0 个样本替换为半导体物理的标称值
                        if loop_idx == 0:
                            c[0] = warm_start_norm.view(-1)
                            print(f"       -> 💉 [{algo}] Injected Warm Start point into Batch 0")

                        y = tracker._evaluate_batch(c)
                        agent.tell(c, y)

                        print(
                            f"      📈 [{algo}] Iteration: {tracker.current_iter}/{MAX_ITERATIONS} | Real MSE: {tracker.best_real_mse:.4f}% (Opt Loss: {tracker.best_opt_loss:.1f}) | Time: {time.time() - tracker.start_time:.1f}s")
                        loop_idx += 1

            except Exception as e:
                if "Max iterations reached" not in str(e) and "Max evals reached" not in str(e):
                    print(f"⚠️ Error during {algo}: {e}")

            duration = time.time() - tracker.start_time
            print(
                f"✅ {algo} (Seed {seed}) Finished. Time: {duration:.1f}s | Best Real MSE: {tracker.best_real_mse:.4f}%")

            df = pd.DataFrame(tracker.history,
                              columns=["Iteration", "Best_Real_MSE", "Best_Opt_Loss", "Elapsed_Time_s"])
            df["Algorithm"] = algo
            df["Seed"] = seed
            all_results_list.append(df)

            pd.concat(all_results_list, ignore_index=True).to_csv(final_csv, index=False)

            if tracker.best_params:
                l_name = out_dir / f"Best_{algo}_S{seed}_MSE{tracker.best_real_mse:.2f}.l"
                export_best_params_to_l_file(MODEL_CARD_PATH, str(l_name), tracker.best_params)
                print(f"    💾 [Saved] {l_name.name}")

    print(f"\n🎉 极其严密的基准测试已完成！结果存放在: {out_dir.absolute()}")


if __name__ == "__main__":
    run_experiment()