# -*- coding: utf-8 -*-
import torch
import os
from concurrent.futures import ThreadPoolExecutor
# [修复] 消除 Windows 下 KMeans 的内存泄漏警告，并提升小数据聚类速度
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import os
import re
from pathlib import Path
from scipy.stats import qmc
from botorch.acquisition import qLogExpectedImprovement
from botorch.optim import optimize_acqf

# 导入配置和模块
from config.turbo_settings import *  # 确保这里包含 USE_KNN_LOCAL_GP, KNN_TOP_BEST, KNN_NEIGHBORS
from optimizer.surrogate import create_gp_model
from optimizer.gatekeeper import Gatekeeper
from config.device_setup import PARAM_MODULES, PARAM_NAMES, PARAM_BOUNDS_DICT
from sklearn.cluster import KMeans

# -------------------------------------------------------------------------
# 全局辅助：参数组索引映射
# -------------------------------------------------------------------------
PARAM_NAME_TO_IDX = {name: i for i, name in enumerate(PARAM_NAMES)}
PARAM_GROUPS = {}
for module_name, params_dict in PARAM_MODULES.items():
    indices = [PARAM_NAME_TO_IDX[p] for p in params_dict.keys()]
    PARAM_GROUPS[module_name] = indices


class TurboState:
    def __init__(self, dim, center):
        self.dim = dim
        self.center = center
        self.length = 0.1
        self.length_min = 0.5 ** 4
        self.length_max = 1.6
        self.failure_counter = 0
        self.success_counter = 0
        self.center_y_val = -float("inf")

    def update(self, Y_next):
        if Y_next.max() > self.center_y_val + 1e-3:
            self.success_counter += 1
            self.failure_counter = 0
        else:
            self.success_counter = 0
            self.failure_counter += 1

        if self.success_counter >= 3:
            self.length = min(self.length * 2.0, self.length_max)
            self.success_counter = 0
        elif self.failure_counter >= 5:
            self.length /= 2.0
            self.failure_counter = 0

        if self.length < self.length_min:
            self.length = 0.1


class TurboAgent:
    def __init__(self, spice_driver):
        self.driver = spice_driver
        self.gatekeeper = Gatekeeper(spice_driver)

        self.train_X = torch.empty(0, PARAM_DIM, dtype=DTYPE, device=DEVICE)
        self.train_Y = torch.empty(0, 1, dtype=DTYPE, device=DEVICE)
        self.trust_regions = []

        self.sdr_lb = torch.zeros(PARAM_DIM, dtype=DTYPE, device=DEVICE)
        self.sdr_ub = torch.ones(PARAM_DIM, dtype=DTYPE, device=DEVICE)

        self.current_stage = 1
        self.iteration_count = 0
        self.ema_sensitivity = None
        self.best_stage_rms = 100.0  # RMS 记录


    def init_samples(self):
        """
        [Scouting Phase]
        逻辑：
        1. 设定初始窗口：以物理中心的 10% 为起点 (Start Small)。
        2. Sobol 侦察：在窗口内均匀撒点。
        3. 边界诊断：检查好点是否撞墙。
        4. 自动扩张：如果撞墙则扩大窗口，但绝不突破物理极限 (Hard Limits)。
        """
        print(f"🚀 [Scouting] Initializing Smart Scouting Protocol...")

        # 1. 设定初始搜索窗口 (Soft Bounds)
        # 我们在归一化空间 [0, 1] 中操作
        # 初始窗口设为 [0.45, 0.55] (即中心的 10%)
        initial_radius = 0.1
        self.sdr_lb = torch.full((PARAM_DIM,), 0.5 - initial_radius, dtype=DTYPE, device=DEVICE)
        self.sdr_ub = torch.full((PARAM_DIM,), 0.5 + initial_radius, dtype=DTYPE, device=DEVICE)

        n_scout_base = 256  # 首轮侦察点数
        iteration = 0
        max_expansions = 5  # 最大扩张次数

        while True:
            # 补盲轮次少采一点，首轮多采一点
            n_current = n_scout_base if iteration == 0 else 64

            # 计算当前窗口占全物理空间的比例 (仅用于打印)
            window_ratio = (self.sdr_ub - self.sdr_lb).mean().item() * 100
            print(f"    🔭 [Round {iteration}] Window: {window_ratio:.1f}% of Global. Sampling n={n_current}...")

            # 2. Sobol 采样 (产生 [0, 1] 的相对坐标)
            sampler = qmc.Sobol(d=PARAM_DIM, scramble=True)
            sample_relative = sampler.random(n=n_current)
            sample_relative_tensor = torch.tensor(sample_relative, dtype=DTYPE, device=DEVICE)

            # 3. 映射到当前的 Soft Bounds
            # 公式: X_global = Soft_LB + X_relative * (Soft_UB - Soft_LB)
            current_width = self.sdr_ub - self.sdr_lb
            x_global = self.sdr_lb + sample_relative_tensor * current_width

            # 4. 执行仿真
            print(f"    🚀 [Parallel] Firing up 8 workers for {len(x_global)} simulations...")
            y_list = []
            rms_list = []
            # 侦察阶段通常跑 cv_macro 或当前 stage 的简单任务
            init_tasks = ['cv_macro']

            def _worker_sim(params):
                # 注意：driver 必须是线程安全的（也就是生成独立的文件名）
                res = self.driver.run_multidelity(params, fidelity='high', active_tasks=init_tasks)
                return res

            # 使用线程池 (max_workers=8 对应你的 8 核)
            # 如果你的 SPICE license 有限子，请调整这个数字
            with ThreadPoolExecutor(max_workers=8) as executor:
                # 将 Tensor 转为 list 传给 map
                # map 会按顺序返回结果，所以不需要担心顺序乱掉
                results = list(executor.map(_worker_sim, x_global))

            # 处理结果
            for res in results:
                y_list.append(-res['loss'])
                rms_list.append(res['rms'])
                if res['rms'] < self.best_stage_rms:
                    self.best_stage_rms = res['rms']

            # 打印一下统计信息，不再刷屏打印每一条
            avg_rms = sum(rms_list) / len(rms_list)
            print(f"    ✅ [Batch Done] Avg RMS: {avg_rms:.2f}%, Best: {self.best_stage_rms:.2f}%")

            # 5. 存入历史数据
            y_tensor = torch.tensor(y_list, dtype=DTYPE, device=DEVICE).unsqueeze(-1)
            if iteration == 0:
                self.train_X = x_global
                self.train_Y = y_tensor
            else:
                self.train_X = torch.cat([self.train_X, x_global])
                self.train_Y = torch.cat([self.train_Y, y_tensor])

            # 6. 边界诊断与扩张
            if iteration >= max_expansions:
                print("    🛑 Max expansions reached. Locking bounds.")
                break

            needs_expand, new_lb, new_ub = self._check_boundaries_and_expand()

            if needs_expand:
                print(f"    ⚠️ [Alert] Edge Detection! Expanding search window...")
                self.sdr_lb = new_lb
                self.sdr_ub = new_ub
                iteration += 1
            else:
                print("    ✅ Terrain looks good. Good points are contained.")
                break

        # 侦察结束，部署战术小队
        self._init_trust_regions_via_clustering()

        # =================================================================
        # [缺失的方法] 边界诊断逻辑
        # =================================================================
    def _check_boundaries_and_expand(self):
        """
        检查 Top-20% 的点是否贴在当前 Soft Bounds 的边界上。
        如果贴边，就向外扩张 Soft Bounds (但不超过 [0, 1])。
        """
        # 如果没有数据，直接返回
        if len(self.train_Y) == 0:
            return False, self.sdr_lb, self.sdr_ub

        # 筛选 Top 20% 的好点 (注意：train_Y 存的是 -Loss，所以值越大越好)
        n_top = max(5, int(len(self.train_Y) * 0.2))
        _, top_indices = torch.topk(self.train_Y.view(-1), k=n_top)
        top_X = self.train_X[top_indices]  # [N_top, Dim]

        new_lb = self.sdr_lb.clone()
        new_ub = self.sdr_ub.clone()
        expanded = False

        for dim in range(PARAM_DIM):
            curr_lb = self.sdr_lb[dim]
            curr_ub = self.sdr_ub[dim]
            width = curr_ub - curr_lb

            dim_vals = top_X[:, dim]

            # --- 检测下界撞墙 (Bottom Hit) ---
            # 判定标准：好点落在 [LB, LB + 5% Width] 区间内
            threshold_lb = curr_lb + 0.05 * width
            n_hit_lb = (dim_vals < threshold_lb).sum().item()

            if n_hit_lb > n_top * 0.3:  # 超过 30% 的好点撞墙
                step = width * 0.5
                target_lb = max(0.0, curr_lb - step)  # 限制在 0.0
                if target_lb < curr_lb - 1e-9:  # 确保确实变小了
                    new_lb[dim] = target_lb
                    expanded = True
                    # print(f"        👉 Dim {dim} Expanding Left -> {target_lb:.3f}")

            # --- 检测上界撞墙 (Top Hit) ---
            threshold_ub = curr_ub - 0.05 * width
            n_hit_ub = (dim_vals > threshold_ub).sum().item()

            if n_hit_ub > n_top * 0.3:
                step = width * 0.5
                target_ub = min(1.0, curr_ub + step)  # 限制在 1.0
                if target_ub > curr_ub + 1e-9:
                    new_ub[dim] = target_ub
                    expanded = True
                    # print(f"        👉 Dim {dim} Expanding Right -> {target_ub:.3f}")

        return expanded, new_lb, new_ub

    def _init_trust_regions(self):
        # 兼容旧接口，直接调用新逻辑
        self._init_trust_regions_via_clustering()


    def _init_trust_regions_via_clustering(self):
        """
        利用侦察数据，通过聚类部署 4 个战术小队 (Trust Regions)。
        摒弃随机游走，全部基于数据驱动。
        """
        if len(self.train_Y) == 0: return
        print(f"    🧩 [Deployment] Analyzing intel to deploy {N_TRUST_REGIONS} Trust Regions...")

        # 1. 准备精英数据
        n_top = max(10, int(len(self.train_Y) * 0.2))
        top_vals, top_indices = torch.topk(self.train_Y.view(-1), k=n_top)
        top_X = self.train_X[top_indices].cpu().numpy()

        # 2. 强制聚类 (K=4)
        # 即使是单峰，切成 4 块也能从不同角度包围极值
        n_clusters = N_TRUST_REGIONS
        self.trust_regions = []

        try:
            kmeans = KMeans(n_clusters=n_clusters, n_init=20)
            kmeans.fit(top_X)
            centers = kmeans.cluster_centers_  # [4, Dim]

            # 按中心点附近的真实 Loss 排序，决定谁是主攻(Ace)
            centers_info = []
            for c in centers:
                c_tensor = torch.tensor(c, dtype=DTYPE, device=DEVICE)
                # 找最近的真实点
                dists = torch.cdist(self.train_X, c_tensor.unsqueeze(0)).squeeze()
                nearest_idx = dists.argmin()
                score = self.train_Y[nearest_idx].item()
                real_X = self.train_X[nearest_idx].clone()
                centers_info.append({'center': c_tensor, 'score': score, 'real_X': real_X})

            # 排序：Score 越大越好 (Loss 越小)
            centers_info.sort(key=lambda x: x['score'], reverse=True)

            # 3. 部署 TR
            for i, info in enumerate(centers_info):
                tr = TurboState(PARAM_DIM, info['center'])

                # TR-0 (Ace): 半径小 (0.1)，精细操作
                # TR-1/2/3 (Squad): 半径稍大 (0.25)，覆盖周围
                tr.length = 0.1 if i == 0 else 0.25

                tr.center_y_val = info['score']
                tr.best_Y = info['score']
                tr.best_X = info['real_X']

                role = "Ace" if i == 0 else f"Squad-{i}"
                self.trust_regions.append(tr)
                print(f"       TR-{i} [{role}]: Anchored (Loss: {-info['score']:.4f})")

        except Exception as e:
            print(f"    ⚠️ Clustering failed ({e}). Fallback to Top-K.")
            # 降级方案：直接取最好的 N 个点作为中心
            for i in range(N_TRUST_REGIONS):
                if i >= len(top_X): break
                tr = TurboState(PARAM_DIM, torch.tensor(top_X[i], device=DEVICE))
                tr.center_y_val = top_vals[i].item()
                tr.best_Y = top_vals[i].item()
                tr.best_X = torch.tensor(top_X[i], device=DEVICE)
                self.trust_regions.append(tr)
    def set_sdr_bounds(self, lb_norm, ub_norm):
        self.sdr_lb = lb_norm
        self.sdr_ub = ub_norm

    def calculate_anisotropic_weights(self, lengthscales, gp_model, train_x):
        sensitivity = 1.0 / (lengthscales + 1e-6)
        if self.ema_sensitivity is None or self.ema_sensitivity.shape != sensitivity.shape:
            self.ema_sensitivity = sensitivity
        else:
            self.ema_sensitivity = 0.8 * self.ema_sensitivity + 0.2 * sensitivity

        tau = 1.0
        raw_weights = self.ema_sensitivity / self.ema_sensitivity.mean()
        weights = raw_weights.pow(1.0 / tau)
        weights = weights / weights.mean()
        weights = torch.clamp(weights, min=0.1, max=10.0)

        if gp_model is not None and train_x is not None:
            with torch.no_grad():
                posterior = gp_model.posterior(train_x)
                avg_std = posterior.variance.sqrt().mean().item()
            if avg_std > 0.2:
                alpha = min(1.0, (avg_std - 0.05) / 0.15)
                weights = (1 - alpha) * weights + alpha * torch.ones_like(weights)
        return weights

    # =================================================================
    # [核心逻辑] 优化迭代 STEP (包含 KNN-Local GP 开关)
    # =================================================================
    def step(self):
        self.iteration_count += 1
        stage_tasks = {1: ['cv_macro'], 2: ['long'], 3: ['short'], 4: ['narrow'], 5: ['small'], 6: None}
        target_rms = STAGE_THRESHOLDS.get(self.current_stage, 10.0)
        max_iter = STAGE_MAX_ITERS.get(self.current_stage, 200)

        if not hasattr(self, 'best_stage_rms'): self.best_stage_rms = 100.0
        current_best_loss = -self.train_Y.max().item() if len(self.train_Y) > 0 else float('inf')

        # --- Stage Switching ---
        switch_reason = ""
        next_stage = self.current_stage

        if self.best_stage_rms < target_rms and self.current_stage < 6:
            switch_reason = f"🎯 Target Met (RMS {self.best_stage_rms:.2f}% < {target_rms}%)"
            next_stage = self.current_stage + 1
        elif self.iteration_count >= max_iter and self.current_stage < 6:
            switch_reason = f"⏰ Timeout (Iter {self.iteration_count} >= {max_iter})"
            next_stage = self.current_stage + 1

        if switch_reason:
            print(f"\n🚀 ===================================================")
            print(f"🚀 [Stage Switch] {switch_reason}")
            print(f"🚀 Entering Stage {next_stage}...")
            self.best_stage_rms = 100.0

            if next_stage > self.current_stage:
                current_best_idx = self.train_Y.argmax()
                legacy_best_params = self.train_X[current_best_idx].clone()
                print(f"    🧹 [Memory Reset] Clearing history from Stage {self.current_stage}...")
                self.train_X = torch.empty(0, PARAM_DIM, dtype=DTYPE, device=DEVICE)
                self.train_Y = torch.empty(0, 1, dtype=DTYPE, device=DEVICE)
                self.ema_sensitivity = None
                if USE_STAGE_WARMUP:
                    self._warmup_for_stage(next_stage, n_pairs=3, override_base_params=legacy_best_params)
                else:
                    print(f"⚠️ [Warm-up Skipped] USE_STAGE_WARMUP={USE_STAGE_WARMUP}. Relying on pure ARD exploration.")
            self.current_stage = next_stage
            self._init_trust_regions()
            self.iteration_count = 0
            current_best_loss = -self.train_Y.max().item() if len(self.train_Y) > 0 else float('inf')
            print(f"🚀 ===================================================\n")

        current_tasks = stage_tasks.get(self.current_stage, None)
        task_disp = str(current_tasks) if current_tasks else '[Global]'
        print(
            f"🔄 Iter {self.iteration_count}/{max_iter} | Stage {self.current_stage} {task_disp} | Loss: {current_best_loss:.4f} | Best RMS: {self.best_stage_rms:.2f}%")

        # =========================================================
        # 🧪 [消融实验开关] Data Selection for GP
        # =========================================================
        window_X = self.train_X
        window_Y = self.train_Y

        if USE_KNN_LOCAL_GP:
            # ---> 开启 KNN-Local GP (O(1) 复杂度)
            if len(self.train_X) > MAX_GP_SAMPLES:
                n_keep_best = KNN_TOP_BEST
                n_keep_knn = MAX_GP_SAMPLES - n_keep_best

                # 1. Top-N Best (Exploitation)
                _, top_indices = torch.topk(self.train_Y.view(-1), k=n_keep_best)

                # 2. KNN Nearest to TR Center (Exploration/Locality)
                best_idx_global = self.train_Y.argmax()
                current_center = self.train_X[best_idx_global].unsqueeze(0)
                dists = torch.cdist(self.train_X, current_center).squeeze()
                _, knn_indices = torch.topk(dists, k=n_keep_knn, largest=False)

                keep_indices = torch.cat([top_indices, knn_indices])
                keep_indices = torch.unique(keep_indices)

                window_X = self.train_X.index_select(0, keep_indices)
                window_Y = self.train_Y.index_select(0, keep_indices)
                # print(f"    🧠 [LocalGP] Active")
        else:
            # ---> 关闭 (Standard Global GP - O(N^3))
            # 可以在这里打印警告，因为如果 N 很大，速度会很慢
            # print(f"    🐢 [GlobalGP] Using full history ({len(self.train_X)} pts)")
            pass

        # =========================================================
        # [Step A] 子空间投影
        # =========================================================
        active_group_names = []
        if self.current_stage == 1:
            active_group_names = ['cv_macro']
        elif self.current_stage == 2:
            active_group_names = ['long']
        elif self.current_stage == 3:
            active_group_names = ['short']
        elif self.current_stage == 4:
            active_group_names = ['narrow']
        elif self.current_stage == 5:
            active_group_names = ['small']
        else:
            active_group_names = ['long', 'short', 'narrow', 'small']

        active_indices = []
        for name in active_group_names:
            if name in PARAM_GROUPS:
                active_indices.extend(PARAM_GROUPS[name])

        active_indices = sorted(list(set(active_indices)))
        if not active_indices: return

        idx_tensor = torch.tensor(active_indices, dtype=torch.long, device=DEVICE)
        sub_train_X = window_X.index_select(1, idx_tensor)

        if len(window_Y) > 0:
            model = create_gp_model(sub_train_X, window_Y, use_warping=USE_INPUT_WARPING)
        else:
            return

        # =========================================================
        # 🕵️‍♂️ [可视化探针] 打印参数灵敏度
        # =========================================================
        if hasattr(model.covar_module, 'base_kernel') and hasattr(model.covar_module.base_kernel, 'lengthscale'):
            ls = model.covar_module.base_kernel.lengthscale.squeeze().detach()
            sensitivity_score = 1.0 / (ls + 1e-6)
            sensitivity_score = sensitivity_score / sensitivity_score.max()
            top_scores, top_indices = torch.topk(sensitivity_score, k=min(5, len(active_indices)))

            print(f"📊 [Sensitivity] Top Params:")
            for rank, (score, idx_in_sub) in enumerate(zip(top_scores, top_indices)):
                real_param_idx = active_indices[idx_in_sub]
                param_name = PARAM_NAMES[real_param_idx]
                bar_len = int(score.item() * 10)
                bar = "█" * bar_len
                print(f"    {param_name:<8}: {score:.4f} {bar}")

        # =========================================================
        # [Step B] 生成候选点
        # =========================================================
        candidates = torch.empty(0, PARAM_DIM, dtype=DTYPE, device=DEVICE)
        for tr in self.trust_regions:
            if hasattr(model.covar_module, 'base_kernel') and hasattr(model.covar_module.base_kernel, 'lengthscale'):
                sub_lengthscales = model.covar_module.base_kernel.lengthscale.squeeze().detach().clone()
            else:
                sub_lengthscales = torch.ones(len(active_indices), device=DEVICE)

            sub_weights = self.calculate_anisotropic_weights(sub_lengthscales, model, sub_train_X)
            center_full = tr.center
            center_sub = center_full.index_select(0, idx_tensor)
            tr_lb_sub = center_sub - (tr.length * sub_weights) / 2.0
            tr_ub_sub = center_sub + (tr.length * sub_weights) / 2.0

            sdr_lb_sub = self.sdr_lb.index_select(0, idx_tensor)
            sdr_ub_sub = self.sdr_ub.index_select(0, idx_tensor)
            combined_lb = torch.clamp(torch.max(tr_lb_sub, sdr_lb_sub), 0.0, 1.0)
            combined_ub = torch.clamp(torch.min(tr_ub_sub, sdr_ub_sub), 0.0, 1.0)

            acq = qLogExpectedImprovement(model, best_f=window_Y.max())
            try:
                X_cand_sub, _ = optimize_acqf(
                    acq, bounds=torch.stack([combined_lb, combined_ub]),
                    q=BATCH_SIZE, num_restarts=5, raw_samples=256,
                    options={"batch_limit": 5, "maxiter": 200}
                )
            except Exception:
                X_cand_sub = torch.rand(BATCH_SIZE, len(active_indices), device=DEVICE)

            X_cand_full = center_full.repeat(len(X_cand_sub), 1).clone()
            for i, col_idx in enumerate(active_indices):
                X_cand_full[:, col_idx] = X_cand_sub[:, i]
            candidates = torch.cat([candidates, X_cand_full])

        # =========================================================
        # [Step C] 精细仿真
        # =========================================================
        valid_X, valid_Y = [], []
        for i, cand in enumerate(candidates):
            passed, penalty = self.gatekeeper.screen(cand, gp_model=model, current_stage=self.current_stage,
                                                     active_indices=active_indices)
            if not passed:
                valid_X.append(cand);
                valid_Y.append(penalty)
                continue

            result = self.driver.run_multidelity(cand, fidelity='high', active_tasks=current_tasks)
            real_loss = result['loss']
            real_rms = result['rms']
            valid_X.append(cand);
            valid_Y.append(-real_loss)

            if real_rms < self.best_stage_rms: self.best_stage_rms = real_rms
            print(f"    [Sim] Cand {i}: Loss={real_loss:.4f} [RMS={real_rms:.2f}%]")

        # =========================================================
        # [Step D] 更新数据
        # =========================================================
        if len(valid_X) > 0:
            prev_best = -self.train_Y.max().item() if len(self.train_Y) > 0 else float('inf')
            X_new = torch.stack(valid_X)
            Y_new = torch.stack([y if torch.is_tensor(y) else torch.tensor(y, device=DEVICE) for y in valid_Y]).view(-1,
                                                                                                                     1)

            self.train_X = torch.cat([self.train_X, X_new])
            self.train_Y = torch.cat([self.train_Y, Y_new])

            current_best = -self.train_Y.max().item()
            if current_best < prev_best:
                best_idx = self.train_Y.argmax()
                best_params = self.train_X[best_idx]
                stage_name_map = {1: 'cv_macro', 2: 'long', 3: 'short', 4: 'narrow', 5: 'small'}
                current_task_name = stage_name_map.get(self.current_stage, 'global')
                self._save_stage_checkpoint(best_params, current_task_name, current_best)

            for tr in self.trust_regions:
                tr.update(Y_new)
                if Y_new.max().item() > tr.center_y_val:
                    best_idx_batch = Y_new.argmax()
                    tr.center = X_new[best_idx_batch]
                    tr.center_y_val = Y_new.max().item()

    # =================================================================
    # [升级版] Stage 预热：SPSA + Mini-LHS
    # =================================================================
    def _warmup_for_stage(self, new_stage, n_pairs=3, override_base_params=None):
        """
        [Hybrid Warm-up]
        1. SPSA: 探测梯度方向 (敏感度)
        2. Mini-LHS: 探测局部地形 (防止 KNN 冷启动数据不足)
        """
        if new_stage >= 6: return

        # 1. 确定当前 Stage 涉及的参数
        active_group_names = []
        if new_stage == 2:
            active_group_names = ['long']
        elif new_stage == 3:
            active_group_names = ['short']
        elif new_stage == 4:
            active_group_names = ['narrow']
        elif new_stage == 5:
            active_group_names = ['small']

        active_indices = []
        for name in active_group_names:
            if name in PARAM_GROUPS: active_indices.extend(PARAM_GROUPS[name])

        # 去重并排序
        active_indices = sorted(list(set(active_indices)))
        if not active_indices: return

        print(f"\n⚡ [Warm-up] Initiating Hybrid Warm-up for Stage {new_stage}...")

        # 2. 确定中心点 (Base Params)
        if override_base_params is not None:
            base_params = override_base_params.clone()
            print("    📍 Center: Legacy best params from previous stage.")
        elif len(self.train_Y) > 0:
            best_idx = self.train_Y.argmax()
            base_params = self.train_X[best_idx].clone()
        else:
            base_params = torch.rand(PARAM_DIM, device=DEVICE)

        warmup_X = []

        # =====================================================
        # Part A: SPSA Probing (保留你的 SPSA 逻辑)
        # =====================================================
        c_k = 0.05  # 扰动步长
        for k in range(n_pairs):
            delta = torch.zeros(PARAM_DIM, device=DEVICE)
            rand_signs = (torch.randint(0, 2, (len(active_indices),), device=DEVICE) * 2 - 1).float()
            idx_tensor = torch.tensor(active_indices, dtype=torch.long, device=DEVICE)
            delta.index_copy_(0, idx_tensor, rand_signs)

            cand_plus = torch.clamp(base_params + c_k * delta, 0.0, 1.0)
            cand_minus = torch.clamp(base_params - c_k * delta, 0.0, 1.0)
            warmup_X.append(cand_plus)
            warmup_X.append(cand_minus)

        print(f"    👉 Generated {len(warmup_X)} SPSA probes.")

        # =====================================================
        # Part B: Local Mini-LHS (新增的核心！)
        # 在中心点周围撒一批点，建立局部 GP 的“地基”
        # =====================================================
        N_LOCAL_LHS = 40 # 稍微多一点，撑起 20 维空间
        LHS_RADIUS = 0.1  # 局部半径 5% (在 [0,1] 空间内)

        print(f"    🎲 Generating {N_LOCAL_LHS} Local-LHS samples (Radius={LHS_RADIUS})...")

        # 使用 Scipy 的 LHS 生成器
        sampler = qmc.LatinHypercube(d=len(active_indices))
        sample = sampler.random(n=N_LOCAL_LHS)  # [N, sub_dim]

        # 将 LHS 样本映射到 [base - radius, base + radius]
        # 注意边界处理，不能超过 [0, 1]
        sample_tensor = torch.tensor(sample, dtype=DTYPE, device=DEVICE)

        # 扩展到全维度
        for i in range(N_LOCAL_LHS):
            # 复制中心点
            cand_lhs = base_params.clone()

            # 计算局部扰动
            # sample 从 [0,1] -> [-1, 1] ->Scale by Radius
            # 这里的逻辑是：我们希望样本均匀分布在中心周围

            # 更简单的映射： sub_val = center + (sample - 0.5) * 2 * radius
            sub_vals_norm = sample_tensor[i]  # [0, 1]
            sub_vals_centered = (sub_vals_norm - 0.5) * 2.0 * LHS_RADIUS  # [-radius, +radius]

            # 加上中心值
            current_sub_vals = base_params[active_indices] + sub_vals_centered

            # 赋值回去
            cand_lhs[active_indices] = current_sub_vals

            # 裁切边界
            cand_lhs = torch.clamp(cand_lhs, 0.0, 1.0)

            warmup_X.append(cand_lhs)

        # =====================================================
        # Part C: 执行仿真 (统一跑)
        # =====================================================
        warmup_Y = []
        stage_tasks_map = {2: ['long'], 3: ['short'], 4: ['narrow'], 5: ['small']}
        current_tasks = stage_tasks_map.get(new_stage, None)

        print(f"    🚀 Running total {len(warmup_X)} warm-up simulations...")

        for i, cand in enumerate(warmup_X):
            # 这里可以不需要 Gatekeeper 那么严格，或者你可以加上
            passed, penalty = self.gatekeeper.screen(cand, gp_model=None)
            if not passed:
                warmup_Y.append(penalty)
                continue

            result = self.driver.run_multidelity(cand, fidelity='high', active_tasks=current_tasks)
            real_loss = result['loss']
            real_rms = result['rms']

            if real_rms < self.best_stage_rms:
                self.best_stage_rms = real_rms

            warmup_Y.append(-real_loss)

        # =====================================================
        # Part D: 存入数据
        # =====================================================
        if len(warmup_X) > 0:
            X_new = torch.stack(warmup_X)
            Y_new_list = [y if torch.is_tensor(y) else torch.tensor(y, device=DEVICE) for y in warmup_Y]
            Y_new = torch.stack(Y_new_list).view(-1, 1)

            self.train_X = torch.cat([self.train_X, X_new])
            self.train_Y = torch.cat([self.train_Y, Y_new])

            # =========================================================
            # 👑 [核心修复] 强制“迁都” (Relocate Trust Region)
            # 这一步至关重要！必须把信赖域建立在新的最佳点之上
            # =========================================================

            # 1. 在所有已知数据中（包含历史保留的 + 刚跑的）找最好的
            current_best_idx = self.train_Y.argmax()
            current_best_val = self.train_Y.max().item()
            new_center = self.train_X[current_best_idx].clone()

            # 2. 强制更新所有信赖域的中心
            print(f"    🏳️ [Relocate] Moving TR Center to new best point (Loss: {-current_best_val:.4f})")

            for tr in self.trust_regions:
                tr.center = new_center
                tr.center_y_val = current_best_val
                # [可选] 重置信赖域大小，防止之前缩得太小，给新 Stage 一个机会
                # 0.1 是个比较健康的初始大小 (对应归一化空间的 10%)
                tr.length = max(tr.length, 0.1)

            print(f"    ✅ Warm-up Finished. Data added: {len(warmup_X)}. Best RMS: {self.best_stage_rms:.2f}%")

    def _denormalize_params(self, normalized_tensor):
        if torch.is_tensor(normalized_tensor):
            vals = normalized_tensor.detach().cpu().numpy().flatten()
        else:
            vals = np.array(normalized_tensor).flatten()
        phys_dict = {}
        for i, name in enumerate(PARAM_NAMES):
            lb, ub = PARAM_BOUNDS_DICT.get(name, (0.0, 1.0))
            phys_dict[name] = lb + vals[i] * (ub - lb)
        return phys_dict

    def _save_stage_checkpoint(self, params_tensor, stage_name, loss_val):
        save_dir = Path("stage_snapshots")
        save_dir.mkdir(exist_ok=True)
        safe_stage_name = str(stage_name).replace("['", "").replace("']", "")
        filename = f"debug_stage{self.current_stage}_{safe_stage_name}_BEST.l"
        output_path = save_dir / filename
        best_params_dict = self._denormalize_params(params_tensor)
        try:
            if not Path(MODEL_CARD_PATH).exists(): return
            content = Path(MODEL_CARD_PATH).read_text(encoding='utf-8', errors='ignore')
            for key, val in best_params_dict.items():
                pattern = re.compile(fr"(\b{key}\b\s*=\s*)(['\"]?[\d\.\+\-eE]+['\"]?)", re.IGNORECASE)
                if pattern.search(content): content = pattern.sub(fr"\g<1>{val:.6g}", content)
            output_path.write_text(content, encoding='utf-8')
            print(f"    💾 [Checkpoint] Saved: {filename} (Loss: {loss_val:.4f})")
        except Exception as e:
            print(f"    ⚠️ [Checkpoint Error] {e}")