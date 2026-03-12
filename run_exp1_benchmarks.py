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

from config.turbo_settings import DEVICE, DTYPE, BATCH_SIZE, MAX_WORKERS, MODEL_CARD_PATH
from config.device_setup import PARAM_NAMES, PIPELINES, PARAM_BOUNDS_DICT
from data.data_manager import DataManager
from spice.spice_driver import SpiceDriver
from optimizer.turbo_agent import HeterogeneousTurboAgent

# 导入基准算法
from optimizer.baselines import run_ga, run_standard_bo

# ================= 实验配置 =================
#ALGORITHMS = ["GA", "Standard_BO", "TuRBO-1", "TuRBO-2"]
ALGORITHMS = ["GA"]
#SEEDS = [10, 20, 30, 40, 50]  # 5 个种子，为了画误差阴影
SEEDS = [10, 20]  # 5 个种子，为了画误差阴影
MAX_EVALS = 400  # 每个算法最多调用 SPICE 300 次 (可以自己调大调小)


TARGET_PIPELINE = "iv_short"
TARGET_STAGE_IDX = 0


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


def denormalize_params(norm_tensor, active_names, bounds_dict):
    norm_np = norm_tensor.detach().cpu().numpy().flatten()
    out = {}
    for i, name in enumerate(active_names):
        low, high = bounds_dict[name]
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


# ================= SPICE 评估追踪器 =================
class EvaluatorTracker:
    def __init__(self, driver, base_params, stage_cfg, dynamic_bounds, max_evals):
        self.driver = driver
        self.base_params = base_params
        self.stage_cfg = stage_cfg
        self.dynamic_bounds = dynamic_bounds
        self.max_evals = max_evals

        self.evals_count = 0
        self.best_loss = float('inf')
        self.history = []
        self.best_params = None  # 记录物理参数冠军
        self.lock = threading.Lock()

    def _evaluate_single(self, norm_array):
        """GA 使用"""
        if self.evals_count >= self.max_evals:
            raise RuntimeError("Max evals reached.")

        norm_tensor = torch.tensor(norm_array, dtype=DTYPE, device=DEVICE)
        cand_phys = denormalize_params(norm_tensor, self.stage_cfg["active_params"], self.dynamic_bounds)

        sim_params = self.base_params.copy()
        sim_params.update(cand_phys)

        res = self.driver.run_stage(sim_params, stage=self.stage_cfg, dynamic_bounds=self.dynamic_bounds,
                                    debug_align=False)
        loss = float(res["loss"])

        with self.lock:
            if self.evals_count < self.max_evals:
                self.evals_count += 1
                if loss < self.best_loss:
                    self.best_loss = loss
                    self.best_params = cand_phys.copy()
                self.history.append((self.evals_count, self.best_loss))
                if self.evals_count % 10 == 0:
                    print(f"      [Tracker] {self.evals_count}/{self.max_evals} | Best: {self.best_loss:.4f}")
        return loss

    def _evaluate_batch(self, norm_tensor_batch):
        """BO 和 TuRBO 使用"""
        batch_size = norm_tensor_batch.shape[0]
        active_names = self.stage_cfg["active_params"]

        tasks = []
        phys_list = []
        for i in range(batch_size):
            p = denormalize_params(norm_tensor_batch[i], active_names, self.dynamic_bounds)
            phys_list.append(p)
            full_p = self.base_params.copy()
            full_p.update(p)
            tasks.append(full_p)

        losses = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [executor.submit(self.driver.run_stage, t, self.stage_cfg, self.dynamic_bounds, False) for t in
                       tasks]
            for i, fut in enumerate(futures):
                res = fut.result()
                l = float(res["loss"])
                losses.append(l)
                with self.lock:
                    if self.evals_count < self.max_evals:
                        self.evals_count += 1
                        if l < self.best_loss:
                            self.best_loss = l
                            self.best_params = phys_list[i].copy()
                        self.history.append((self.evals_count, self.best_loss))

        return torch.tensor([-l for l in losses], dtype=DTYPE, device=DEVICE).view(-1, 1)


# ================= 主实验函数 =================
def run_experiment():
    print("=" * 60)
    print("🔬 [Benchmark] Starting Full Experiment with Auto-Saving")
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

    out_dir = Path("./extraction_results")
    out_dir.mkdir(exist_ok=True)
    final_csv = out_dir / "Experiment_1_Convergence_Data.csv"
    all_results_list = []

    for algo in ALGORITHMS:
        for seed in SEEDS:
            print(f"\n▶️ Running {algo} | Seed: {seed} | Dim: {dim}")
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
                            f"      📈 [{algo} Progress] Evals: {tracker.evals_count}/{MAX_EVALS} | Real Best Loss: {tracker.best_loss:.4f}")
            except Exception as e:
                if "Max evals reached" not in str(e): print(f"⚠️ Error during {algo}: {e}")

            duration = time.time() - start_t
            print(f"✅ {algo} (Seed {seed}) Finished. Time: {duration:.1f}s | Best Loss: {tracker.best_loss:.4f}")

            # --- 💾 关键：立即保存当前种子数据 ---
            df = pd.DataFrame(tracker.history, columns=["Evaluations", "Best_Loss"])
            df["Algorithm"] = algo
            df["Seed"] = seed
            all_results_list.append(df)

            # 覆盖写入总 CSV
            pd.concat(all_results_list, ignore_index=True).to_csv(final_csv, index=False)

            # 导出最优 .l 模型卡
            if tracker.best_params:
                l_name = out_dir / f"Best_{algo}_S{seed}_L{tracker.best_loss:.2f}.l"
                export_best_params_to_l_file(MODEL_CARD_PATH, str(l_name), tracker.best_params)
                print(f"    💾 [Saved] CSV and {l_name.name}")

    print(f"\n🎉 所有实验已完成！结果存放在: {out_dir.absolute()}")


if __name__ == "__main__":
    run_experiment()