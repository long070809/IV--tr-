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
    start_time = time.time()
    np.random.seed(seed)
    bounds = [(0.0, 1.0) for _ in range(dim)]

    # 🚀 核心修改：强制让种群规模严格等于你的 CPU 物理核数 (16)
    actual_pop_size = MAX_WORKERS

    # 🚀 直接生成 (16, 20) 的初始种群矩阵
    # 这样写比 popsize=0.8 更稳，SciPy 会直接锁定种群总数为 16
    initial_population = np.random.uniform(0.0, 1.0, size=(actual_pop_size, dim))

    # 计算最大代数 (400 / 16 = 25 代)
    max_iters = max(1, max_evals // actual_pop_size)

    print(f"    🧬 [GA] Starting GA with Hardware-Aligned Pop Size: {actual_pop_size} (Max Gens: {max_iters})...")

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            result = differential_evolution(
                func=eval_func,
                bounds=bounds,
                strategy='best1bin',
                maxiter=max_iters,
                init=initial_population,  # 🚀 传入矩阵，接管初始化！
                seed=seed,
                workers=executor.map,
                updating='deferred',
                disp=False
            )
    except Exception as e:
        if "Max evals reached" in str(e):
            pass
        else:
            raise e

    elapsed_time = time.time() - start_time
    print(f"    🧬 [GA] Finished in {elapsed_time:.2f} seconds.")



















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
        acq_func = qExpectedImprovement(model=model, best_f=best_f)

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