# -*- coding: utf-8 -*-
import time
import pandas as pd
import torch
import numpy as np
import concurrent.futures
from pathlib import Path
import multiprocessing

from config.turbo_settings import DEVICE, DTYPE, BATCH_SIZE, MAX_WORKERS, MODEL_CARD_PATH
from config.device_setup import PARAM_NAMES, PIPELINES, PARAM_BOUNDS_DICT
from data.data_manager import DataManager
from spice.spice_driver import SpiceDriver
from optimizer.turbo_agent import HeterogeneousTurboAgent
from optimizer.baselines import run_ga, run_standard_bo

import threading

# 🚀 设置跑哪些算法
#ALGORITHMS = ["GA", "Standard_BO", "TuRBO-2"]
ALGORITHMS = ["TuRBO-1"]
SEEDS = [10]
MAX_EVALS = 800

# 🚀 目标：直接上 36 维全局提取！
TARGET_PIPELINE = "ultimate_36D"
TARGET_STAGE_IDX = 0

def save_model_card_from_template(template_path, output_path, params_to_write):
    import re
    template_path = Path(template_path)
    content = template_path.read_text(encoding="utf-8", errors="ignore")
    replaced = 0
    for key, val in params_to_write.items():
        pattern = re.compile(rf"(\b{re.escape(key)}\b\s*=\s*)(['\"]?[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?['\"]?)", re.IGNORECASE)
        if pattern.search(content):
            content = pattern.sub(rf"\g<1>{val:.6g}", content)
            replaced += 1
    Path(output_path).write_text(content, encoding="utf-8")
    print(f"    💾 Saved .l file: {Path(output_path).name} (Updated {replaced} params)")
# 你的归一化工具函数
# 🚀 [新增] 告诉算法，哪些参数需要用“对数空间”去探索？
# 把那些跨越了 3 个数量级以上，或者你觉得需要极高精度的参数名字写进来
LOG_SCALE_PARAMS = ["rdsw","u0"]  # 根据你的 device_setup 里的名字修改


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


def load_params_from_model_card(model_card_path, param_names):
    import re
    path = Path(model_card_path)
    text = path.read_text(encoding="utf-8", errors="ignore")
    out = {}
    for name in param_names:
        pat = re.compile(rf"(?:^|\s|\+)\s*{re.escape(name)}\s*=\s*([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)", re.IGNORECASE)
        m = pat.search(text)
        out[name] = float(m.group(1)) if m else None
    return out


# 封装了并行逻辑的 Tracker (现在单次评估极度昂贵，耗时会显著拉长)
# ================= 替换从这里开始 =================

class EvaluatorTracker:
    def __init__(self, driver, base_params, stage_cfg, dynamic_bounds, max_evals):
        self.driver = driver
        self.base_params = base_params
        self.stage_cfg = stage_cfg
        self.dynamic_bounds = dynamic_bounds
        self.max_evals = max_evals
        self.evals_count = 0
        self.best_loss = float('inf')
        self.best_params_dict = {}  # 🚀 [新增] 专门用来保存最优参数的保险箱
        self.history = []
        self.lock = threading.Lock()
        self.start_time = time.time()

    def _evaluate_single(self, norm_array):
        """给 GA 用的单点评估"""
        if self.evals_count >= self.max_evals: raise RuntimeError("Max evals reached")
        norm_tensor = torch.tensor(norm_array, dtype=DTYPE, device=DEVICE)
        cand_phys = denormalize_params(norm_tensor, self.stage_cfg["active_params"], self.dynamic_bounds)

        sim_params = self.base_params.copy()
        sim_params.update(cand_phys)

        res = self.driver.run_stage(sim_params, stage=self.stage_cfg, dynamic_bounds=self.dynamic_bounds)
        loss = float(res["loss"])

        with self.lock:
            if self.evals_count < self.max_evals:
                self.evals_count += 1
                if loss < self.best_loss:
                    self.best_loss = loss
                    self.best_params_dict = cand_phys.copy()  # 🚀 [新增] 发现更好结果，立刻保存参数！
                elapsed = time.time() - self.start_time
                self.history.append((self.evals_count, self.best_loss, elapsed))
        return loss

    def _evaluate_batch(self, norm_tensor_batch):
        """给 BO 和 TuRBO 用的批量评估"""
        batch_size = norm_tensor_batch.shape[0]
        active_names = self.stage_cfg["active_params"]

        tasks = []
        cand_list = []
        for i in range(batch_size):
            cand_phys = denormalize_params(norm_tensor_batch[i], active_names, self.dynamic_bounds)
            sim_params = self.base_params.copy()
            sim_params.update(cand_phys)
            tasks.append(sim_params)
            cand_list.append(cand_phys)

        losses = []
        # 使用 map 保证返回结果的顺序与任务顺序一致
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            results = list(
                executor.map(lambda p: self.driver.run_stage(p, self.stage_cfg, self.dynamic_bounds, False), tasks))

        for i, res in enumerate(results):
            l = float(res["loss"])
            losses.append(l)
            with self.lock:
                if self.evals_count < self.max_evals:
                    self.evals_count += 1
                    if l < self.best_loss:
                        self.best_loss = l
                        self.best_params_dict = cand_list[i].copy()  # 🚀 [新增] 把对应的最优参数保存下来
                    elapsed = time.time() - self.start_time
                    self.history.append((self.evals_count, self.best_loss, elapsed))

        return torch.tensor([-l for l in losses], dtype=DTYPE, device=DEVICE).view(-1, 1)


def run_experiment():
    print("=" * 60)
    print("🔥 [ULTIMATE BENCHMARK] 41D Global Parameter Extraction")
    print("=" * 60)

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

    print(f"🎯 提取维度: {dim}D (CV + Long + Short 全域耦合)")

    out_dir = Path("./extraction_results")
    out_dir.mkdir(exist_ok=True)
    final_csv = out_dir / f"Benchmark_{dim}D_Results.csv"
    all_results_list = []

    for algo in ALGORITHMS:
        for seed in SEEDS:
            print(f"\n▶️ Running {algo} | Seed: {seed} | Dim: {dim}D")
            tracker = EvaluatorTracker(driver, base_params, stage_cfg, dynamic_bounds, MAX_EVALS)

            start_t = time.time()
            try:
                if algo == "GA":
                    run_ga(tracker._evaluate_single, dim, MAX_EVALS, seed)
                elif algo == "Standard_BO":
                    run_standard_bo(tracker._evaluate_batch, dim, MAX_EVALS, BATCH_SIZE, seed)
                elif algo.startswith("TuRBO"):
                    n_tr = int(algo.split("-")[1])
                    bounds_t = torch.zeros((2, dim), dtype=DTYPE, device=DEVICE);
                    bounds_t[1] = 1.0
                    agent = HeterogeneousTurboAgent(bounds=bounds_t, active_param_names=active_names,
                                                    n_trust_regions=n_tr, batch_size=BATCH_SIZE, seed=seed)
                    while tracker.evals_count < MAX_EVALS:
                        c = agent.ask()
                        y = tracker._evaluate_batch(c)
                        agent.tell(c, y)
                        print(
                            f"      📈 [{algo}] Evals: {tracker.evals_count}/{MAX_EVALS} | Loss: {tracker.best_loss:.2f} | Time: {time.time() - tracker.start_time:.1f}s")
            except Exception as e:
                if "Max evals reached" not in str(e): print(f"⚠️ Error: {e}")

            print(
                f"✅ {algo} (Seed {seed}) Finished in {time.time() - start_t:.1f}s | Best Loss: {tracker.best_loss:.2f}")

            # 🚀 [新增] 跑完一个算法后，立即生成这个算法专属的模型卡！
            if tracker.best_params_dict:
                final_params = base_params.copy()
                final_params.update(tracker.best_params_dict)
                model_name = f"model_41D_{algo}_Seed{seed}_Loss{int(tracker.best_loss)}.l"
                save_model_card_from_template(MODEL_CARD_PATH, out_dir / model_name, final_params)

            df = pd.DataFrame(tracker.history, columns=["Evaluations", "Best_Loss", "Elapsed_Time_s"])
            df["Algorithm"] = algo
            df["Seed"] = seed
            all_results_list.append(df)

            merged_df = pd.concat(all_results_list, ignore_index=True)
            merged_df.to_csv(final_csv, index=False)


# ================= 替换到这里结束 =================


if __name__ == "__main__":
    run_experiment()