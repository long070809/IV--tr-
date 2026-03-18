# -*- coding: utf-8 -*-
import torch
import numpy as np
from scipy.optimize import differential_evolution
from botorch.models import SingleTaskGP
from botorch.models.transforms import Standardize
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch import fit_gpytorch_mll
from botorch.acquisition import qExpectedImprovement
from botorch.optim import optimize_acqf
from botorch.utils.transforms import normalize, unnormalize
from botorch.acquisition.logei import qLogExpectedImprovement

from config.turbo_settings import DEVICE, DTYPE
import concurrent.futures
from config.turbo_settings import MAX_WORKERS # 导入你的最大线程数
import time  # 🚀 [新增] 导入时间模块


# ==========================================
# 1. 遗传算法 (GA) 封装
# ==========================================
import numpy as np
import concurrent.futures
from scipy.optimize import differential_evolution
from config.turbo_settings import MAX_WORKERS  # 你的最大线程数 (16)
import time


def run_ga(eval_func, dim, max_evals, seed):
    """
    [纯正标准遗传算法 Standard Real-Coded GA]
    为了进行严谨的消融实验，这里不使用自带协方差自适应的差分进化(DE)，
    而是采用最基础的 GA 算子：锦标赛选择 + 均匀交叉 + 高斯变异。
    它将完美展示传统进化算法在 20 维强耦合物理空间中的“迷失”。
    """
    start_time = time.time()
    np.random.seed(seed)

    # 强制让种群规模严格等于 CPU 物理核数 (保证并发满载)
    pop_size = max(5, MAX_WORKERS)

    # 初始化种群 (0~1之间的均匀分布)
    population = np.random.uniform(0.0, 1.0, size=(pop_size, dim))
    fitness = np.zeros(pop_size)

    print(f"    🧬 [Standard GA] Starting with Pop Size: {pop_size} (Max Evals: {max_evals})...")

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            # 1. 初始种群评估
            results = list(executor.map(eval_func, population))
            fitness = np.array(results)
            evals_done = pop_size

            # 主循环
            while evals_done < max_evals:
                new_population = np.zeros_like(population)

                # 🥇  elitism: 保留最优秀的一个个体 (Loss最小)
                best_idx = np.argmin(fitness)
                new_population[0] = population[best_idx]

                # 生成新一代
                for i in range(1, pop_size):
                    # --- 锦标赛选择 (Tournament Selection) ---
                    # 随机挑3个人，选适应度最好（Loss最小）的作为父母
                    p1_idx = np.random.choice(pop_size, 3, replace=False)
                    p1 = population[p1_idx[np.argmin(fitness[p1_idx])]]

                    p2_idx = np.random.choice(pop_size, 3, replace=False)
                    p2 = population[p2_idx[np.argmin(fitness[p2_idx])]]

                    # --- 均匀交叉 (Uniform Crossover) ---
                    child = np.copy(p1)
                    crossover_mask = np.random.rand(dim) < 0.5
                    child[crossover_mask] = p2[crossover_mask]

                    # --- 高斯变异 (Gaussian Mutation) ---
                    # 变异概率设为 1/dim (业界标准)
                    mutation_mask = np.random.rand(dim) < (1.0 / dim)
                    mutation_step = np.random.normal(0, 0.1, size=dim)  # 步长0.1
                    child[mutation_mask] += mutation_step[mutation_mask]

                    # 边界截断 [0, 1]
                    child = np.clip(child, 0.0, 1.0)
                    new_population[i] = child

                # 评估新种群
                population = new_population
                results = list(executor.map(eval_func, population))
                fitness = np.array(results)
                evals_done += pop_size

                current_best = np.min(fitness)
                # print(f"    🧬 [Standard GA] Evals: {evals_done}/{max_evals} | Best Loss: {current_best:.4f}")

    except Exception as e:
        if "Max evals reached" in str(e):
            pass  # 正常结束
        else:
            raise e

    elapsed_time = time.time() - start_time
    print(f"    🧬 [Standard GA] Finished in {elapsed_time:.2f} seconds.")



















# ==========================================
# 2. 标准全局贝叶斯优化 (Standard BO) 封装
# ==========================================
def run_standard_bo(eval_func_batch, dim, max_evals, batch_size, seed):
    """
    使用 BoTorch 实现最标准的全局贝叶斯优化 (无信赖域，使用 qEI)。
    """
    start_time = time.time()  # ⏱️ 记录开始时间
    torch.manual_seed(seed)

    # 1. 初始化 (强制对齐 40 次)
    n_init = max(2 * dim, batch_size * 2)
    sobol = torch.quasirandom.SobolEngine(dimension=dim, scramble=True, seed=seed)
    train_X = sobol.draw(n_init).to(dtype=DTYPE, device=DEVICE)

    print(f"    📊 [Standard BO] Initialization with {n_init} Sobol points...")
    train_Y = eval_func_batch(train_X)

    evals_done = n_init
    bounds = torch.tensor([[0.0] * dim, [1.0] * dim], dtype=DTYPE, device=DEVICE)

    # 2. BO 主循环
    while evals_done < max_evals:
        outcome_tf = Standardize(m=1)
        model = SingleTaskGP(train_X, train_Y, outcome_transform=outcome_tf).to(device=DEVICE, dtype=DTYPE)
        mll = ExactMarginalLogLikelihood(model.likelihood, model)

        try:
            fit_gpytorch_mll(mll)
        except Exception:
            pass

        best_f = train_Y.max()
        #acq_func = qExpectedImprovement(model=model, best_f=best_f)
        acq_func = qLogExpectedImprovement(model=model, best_f=best_f)

        # qUCB/qEI 的求导很慢，这是 BO 耗时的主要原因
        candidates, _ = optimize_acqf(
            acq_function=acq_func,
            bounds=bounds,
            q=batch_size,
            num_restarts=5,
            raw_samples=128,
        )

        new_Y = eval_func_batch(candidates)

        train_X = torch.cat([train_X, candidates], dim=0)
        train_Y = torch.cat([train_Y, new_Y], dim=0)

        evals_done += batch_size
        print(f"    📊 [Standard BO] Evals: {evals_done}/{max_evals} | Best Loss: {-train_Y.max().item():.4f}")

    elapsed_time = time.time() - start_time
    print(f"    📊 [Standard BO] Finished in {elapsed_time:.2f} seconds (approx {elapsed_time/60:.2f} mins).")