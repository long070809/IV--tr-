# -*- coding: utf-8 -*-
import os
import torch
import numpy as np
import re
from pathlib import Path
from scipy.stats import qmc
from concurrent.futures import ThreadPoolExecutor
from sklearn.cluster import KMeans
from botorch.acquisition import qLogExpectedImprovement
from botorch.optim import optimize_acqf

# [环境设置] 强制单线程 KMeans 以避免 Windows 下的内存泄漏
os.environ["OMP_NUM_THREADS"] = "1"

# 导入配置和模块
from config.turbo_settings import *
from optimizer.surrogate import create_gp_model
from optimizer.gatekeeper import Gatekeeper
from config.device_setup import PARAM_MODULES, PARAM_NAMES, PARAM_BOUNDS_DICT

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
        # [策略] 初始步长给大一点，防止被 ASPA 权重压得太死
        self.length = 0.25
        self.length_min = 0.5 ** 7
        self.length_max = 1.6
        self.failure_counter = 0
        self.success_counter = 0
        self.center_y_val = -float("inf")
        self.role = "General"

    def update(self, Y_next):
        # Y_next 是一个 batch (e.g. [2, 1])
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
            self.length = 0.1  # 重置机制


class TurboAgent:
    def __init__(self, spice_driver):
        self.driver = spice_driver
        self.gatekeeper = Gatekeeper(spice_driver)

        # 核心数据存储 (始终存储 20 维全参数数据)
        self.train_X = torch.empty(0, PARAM_DIM, dtype=DTYPE, device=DEVICE)
        self.train_Y = torch.empty(0, 1, dtype=DTYPE, device=DEVICE)
        self.trust_regions = []

        # 物理边界 (Soft Bounds)
        self.sdr_lb = torch.zeros(PARAM_DIM, dtype=DTYPE, device=DEVICE)
        self.sdr_ub = torch.ones(PARAM_DIM, dtype=DTYPE, device=DEVICE)

        # [新增] ASPA & 降维相关状态
        self.active_indices = list(range(PARAM_DIM))
        self.aspa_weights = None
        self.stage_base_params = None
        self.ema_sensitivity = None

        self.current_stage = 1
        self.iteration_count = 0
        self.best_stage_rms = 100.0

    # =========================================================
    # [工具] 辅助函数
    # =========================================================
    def _embed_to_full(self, x_sub):
        """将子空间点嵌入回全参数空间"""
        batch_size = x_sub.shape[0]
        x_full = self.stage_base_params.clone().unsqueeze(0).repeat(batch_size, 1)
        for i, col_idx in enumerate(self.active_indices):
            x_full[:, col_idx] = x_sub[:, i]
        return x_full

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

    def _load_initial_params(self):
        """从 model card 读取初始参数值"""
        if not Path(MODEL_CARD_PATH).exists():
            print(f"    ⚠️ [Init] Model card not found. Defaulting to 0.5.")
            return torch.full((PARAM_DIM,), 0.5, dtype=DTYPE, device=DEVICE)

        content = Path(MODEL_CARD_PATH).read_text(encoding='utf-8', errors='ignore')
        print(f"    📂 [Init] Parsing initial values from {MODEL_CARD_PATH}...")

        initial_norm_vals = []
        for name in PARAM_NAMES:
            lb, ub = PARAM_BOUNDS_DICT.get(name, (0.0, 1.0))
            pattern = re.compile(fr"(?:^|\s|\+){name}\s*=\s*([-+]?[\d\.]+([eE][-+]?\d+)?)", re.IGNORECASE)
            match = pattern.search(content)

            if match:
                phys_val = float(match.group(1))
                if ub > lb + 1e-9:
                    norm_val = (phys_val - lb) / (ub - lb)
                else:
                    norm_val = 0.5
                if norm_val < 0.0 or norm_val > 1.0:
                    norm_val = max(0.0, min(1.0, norm_val))
            else:
                norm_val = 0.5
            initial_norm_vals.append(norm_val)

        return torch.tensor(initial_norm_vals, dtype=DTYPE, device=DEVICE)

    # =========================================================
    # [ASPA] Finite Difference 敏感度分析
    # =========================================================
    def _run_aspa_analysis(self, center_params):
        print(f"    🔬 [ASPA] Stage-wise Sensitivity (finite difference)...")

        # 1. 选定参数范围
        stage_map = {1: ['cv_macro'], 2: ['long'], 3: ['short'], 4: ['narrow'], 5: ['small']}
        curr_s = int(self.current_stage)
        active_groups = stage_map.get(curr_s, [])

        candidate_indices = []
        for grp in active_groups:
            if grp in PARAM_GROUPS: candidate_indices.extend(PARAM_GROUPS[grp])
        candidate_indices = sorted(list(set(candidate_indices)))

        if not candidate_indices: candidate_indices = list(range(PARAM_DIM))
        print(f"       🎯 Focusing on {len(candidate_indices)} params in groups {active_groups}")

        # 2. 生成差分任务
        c_step = 0.05
        tasks = [];
        param_for_pair = []
        center_params = center_params.to(DEVICE)

        for j in candidate_indices:
            delta = torch.zeros(PARAM_DIM, device=DEVICE)
            delta[j] = 1.0
            p_plus = torch.clamp(center_params + c_step * delta, 0.0, 1.0)
            p_minus = torch.clamp(center_params - c_step * delta, 0.0, 1.0)
            tasks.append(p_plus);
            tasks.append(p_minus)
            param_for_pair.append(j)

        print(f"       Running {len(tasks)} finite-difference probes on 8 workers...")
        current_tasks = active_groups

        def _worker_loss(p):
            return self.driver.run_multidelity(p, fidelity='high', active_tasks=current_tasks)['loss']

        with ThreadPoolExecutor(max_workers=8) as executor:
            loss_results = list(executor.map(_worker_loss, tasks))

        # 3. 计算敏感度
        sensitivity = torch.zeros(PARAM_DIM, device=DEVICE)
        for k, j in enumerate(param_for_pair):
            l_p = loss_results[2 * k];
            l_m = loss_results[2 * k + 1]
            dy = abs(l_p - l_m)
            sensitivity[j] = dy / (2 * c_step)

        # 4. 排序与打印
        cand_sens = sensitivity[candidate_indices]
        sorted_vals, sorted_local_idx = torch.sort(cand_sens, descending=True)

        print("    📊 [ASPA Insight] Stage Parameter Sensitivity:")
        max_sens = sorted_vals[0].item() if len(sorted_vals) > 0 else 0.0

        printed = 0
        for loc in sorted_local_idx:
            global_idx = candidate_indices[loc]
            val = sensitivity[global_idx].item()
            if val < 1e-9: break
            name = PARAM_NAMES[global_idx]
            bar = "█" * int(val / max_sens * 10) if max_sens > 0 else ""
            print(f"       #{printed + 1} {name:<8}: {val:.4f} {bar}")
            printed += 1
            if printed >= 10: break

        # 5. 降维 Top-K
        n_limit = 10
        if max_sens < 1e-9:
            print("    ⚠️ [ASPA] All sensitivities ~ 0, fallback to all stage params.")
            self.active_indices = candidate_indices
        else:
            top_k = min(n_limit, len(candidate_indices))
            top_local_idx = sorted_local_idx[:top_k]
            self.active_indices = [candidate_indices[i] for i in top_local_idx]
            self.active_indices.sort()

        # 6. 计算混合权重
        active_sensitivity = sensitivity[self.active_indices]
        if active_sensitivity.mean() > 1e-9:
            self.aspa_weights = active_sensitivity / active_sensitivity.mean()
        else:
            self.aspa_weights = torch.ones(len(self.active_indices), device=DEVICE)
        # 师兄建议：放宽权重范围，避免过度限制
        self.aspa_weights = torch.clamp(self.aspa_weights, 0.3, 3.0)

        print(
            f"    ✂️ [Active Subspace] Selected {len(self.active_indices)} from {len(candidate_indices)} stage params.")
        print(f"       Active: {[PARAM_NAMES[i] for i in self.active_indices]}")

    def calculate_anisotropic_weights(self, lengthscales, gp_model):
        ard_sensitivity = 1.0 / (lengthscales + 1e-6)
        ard_weights = ard_sensitivity / ard_sensitivity.mean()
        if self.aspa_weights is not None:
            alpha = 0.5
            combined = alpha * self.aspa_weights + (1 - alpha) * ard_weights
        else:
            combined = ard_weights
        combined = combined / combined.mean()
        combined = torch.clamp(combined, 0.2, 4.0)
        return combined

    # =========================================================
    # [核心] 初始化采样
    # =========================================================
    def init_samples(self, base_params=None):
        print(f"🚀 [Scouting] Initializing Smart Scouting Protocol...")

        if base_params is not None:
            self.stage_base_params = base_params.clone()
        elif len(self.train_Y) > 0:
            best_idx = self.train_Y.argmax()
            self.stage_base_params = self.train_X[best_idx].clone()
        else:
            self.stage_base_params = self._load_initial_params()

        if USE_ASPA_WARMUP:
            self._run_aspa_analysis(self.stage_base_params)
        else:
            self.active_indices = list(range(PARAM_DIM))
            self.aspa_weights = torch.ones(PARAM_DIM, device=DEVICE)

        initial_radius = 0.3
        self.sdr_lb = torch.clamp(self.stage_base_params - initial_radius, 0.0, 1.0)
        self.sdr_ub = torch.clamp(self.stage_base_params + initial_radius, 0.0, 1.0)

        n_scout_base = 256
        iteration = 0
        max_expansions = 5

        while True:
            sub_dim = len(self.active_indices)
            n_current = n_scout_base if iteration == 0 else 64
            print(f"    🔭 [Round {iteration}] Sampling n={n_current}...")

            sampler = qmc.Sobol(d=sub_dim, scramble=True)
            sample_sub = sampler.random(n=n_current)
            sample_sub_tensor = torch.tensor(sample_sub, dtype=DTYPE, device=DEVICE)

            lb_sub = self.sdr_lb[self.active_indices]
            ub_sub = self.sdr_ub[self.active_indices]
            x_global = self._embed_to_full(lb_sub + sample_sub_tensor * (ub_sub - lb_sub))

            print(f"    🚀 [Parallel] Firing up 8 workers...")
            active_groups = {1: ['cv_macro'], 2: ['long'], 3: ['short'], 4: ['narrow'], 5: ['small']}.get(
                int(self.current_stage), [])

            def _worker_sim(params):
                return self.driver.run_multidelity(params, fidelity='high', active_tasks=active_groups)

            with ThreadPoolExecutor(max_workers=8) as executor:
                results = list(executor.map(_worker_sim, x_global))

            y_list, rms_list = [], []
            for res in results:
                y_list.append(-res['loss'])
                rms_list.append(res['rms'])
                if res['rms'] < self.best_stage_rms: self.best_stage_rms = res['rms']

            print(f"    ✅ [Batch Done] Avg RMS: {sum(rms_list) / len(rms_list):.2f}%, Best: {self.best_stage_rms:.2f}%")

            y_tensor = torch.tensor(y_list, dtype=DTYPE, device=DEVICE).unsqueeze(-1)
            if iteration == 0:
                self.train_X = x_global;
                self.train_Y = y_tensor
            else:
                self.train_X = torch.cat([self.train_X, x_global])
                self.train_Y = torch.cat([self.train_Y, y_tensor])

            if iteration >= max_expansions: break
            needs_expand, new_lb, new_ub = self._check_boundaries_and_expand()
            if needs_expand:
                print(f"    ⚠️ [Alert] Edge Detection! Expanding...")
                self.sdr_lb = new_lb;
                self.sdr_ub = new_ub
                iteration += 1
            else:
                print("    ✅ Terrain looks good.")
                break

        self._init_trust_regions_via_clustering()

    def _check_boundaries_and_expand(self):
        if len(self.train_Y) == 0: return False, self.sdr_lb, self.sdr_ub
        n_top = max(5, int(len(self.train_Y) * 0.2))
        _, top_indices = torch.topk(self.train_Y.view(-1), k=n_top)
        top_X = self.train_X[top_indices]
        new_lb, new_ub = self.sdr_lb.clone(), self.sdr_ub.clone()
        expanded = False

        for dim in self.active_indices:
            curr_lb, curr_ub = self.sdr_lb[dim], self.sdr_ub[dim]
            width = curr_ub - curr_lb
            vals = top_X[:, dim]
            if (vals < curr_lb + 0.05 * width).sum() > n_top * 0.3:
                new_lb[dim] = max(0.0, curr_lb - width * 0.5);
                expanded = True
            if (vals > curr_ub - 0.05 * width).sum() > n_top * 0.3:
                new_ub[dim] = min(1.0, curr_ub + width * 0.5);
                expanded = True
        return expanded, new_lb, new_ub

    def _init_trust_regions_via_clustering(self):
        if len(self.train_Y) == 0: return
        print(f"    🧩 [Tactics] Deploying 4 TRs (Ace/Squad/Scout) with Batch=2...")
        self.trust_regions = []

        # 1. Ace
        best_idx = self.train_Y.argmax()
        ace_center = self.train_X[best_idx]
        self._deploy_tr(ace_center, self.train_Y[best_idx], "Ace", 0.1)

        # 2. Squads
        n_top = max(20, int(len(self.train_Y) * 0.25))
        _, top_indices = torch.topk(self.train_Y.view(-1), k=n_top)
        top_X = self.train_X[top_indices].cpu().numpy()
        try:
            kmeans = KMeans(n_clusters=2, n_init=10)
            kmeans.fit(top_X)
            for i, c in enumerate(kmeans.cluster_centers_):
                c_tensor = torch.tensor(c, dtype=DTYPE, device=DEVICE)
                dists = torch.cdist(self.train_X, c_tensor.unsqueeze(0)).squeeze()
                nearest_idx = dists.argmin()
                if torch.norm(self.train_X[nearest_idx] - ace_center) > 0.1:
                    self._deploy_tr(self.train_X[nearest_idx], self.train_Y[nearest_idx], f"Squad-{i}", 0.2)
        except Exception as e:
            print(f"    ⚠️ Clustering warning: {e}")

        # 3. Scouts
        while len(self.trust_regions) < 4:
            cand = torch.rand(PARAM_DIM, device=DEVICE)
            if len(self.trust_regions) > 0:
                for _ in range(5):
                    if torch.norm(cand - ace_center) > 0.3: break
                    cand = torch.rand(PARAM_DIM, device=DEVICE)
            self._deploy_tr(cand, -float('inf'), f"Scout-{len(self.trust_regions)}", 0.4)

    def _deploy_tr(self, center, score, role, length):
        tr = TurboState(PARAM_DIM, center)
        tr.center_y_val = score.item() if torch.is_tensor(score) else score
        tr.length = length
        tr.role = role
        self.trust_regions.append(tr)
        print(f"       TR [{role:<8}]: Len={length:.2f}, Loss={-tr.center_y_val:.4f}")

    def step(self):
        self.iteration_count += 1
        active_groups = {1: ['cv_macro'], 2: ['long'], 3: ['short'], 4: ['narrow'], 5: ['small']}.get(
            int(self.current_stage), [])
        target_rms = STAGE_THRESHOLDS.get(self.current_stage, 10.0)
        max_iter = STAGE_MAX_ITERS.get(self.current_stage, 200)

        if not hasattr(self, 'best_stage_rms'): self.best_stage_rms = 100.0

        current_best_loss = -self.train_Y.max().item() if len(self.train_Y) > 0 else float('inf')
        switch_reason = ""
        if self.best_stage_rms < target_rms and self.current_stage < 6:
            switch_reason = f"🎯 Target Met ({self.best_stage_rms:.2f}% < {target_rms}%)"
        elif self.iteration_count >= max_iter and self.current_stage < 6:
            switch_reason = f"⏰ Timeout ({self.iteration_count} >= {max_iter})"

        if switch_reason:
            print(f"\n🚀 ===================================================")
            print(f"🚀 [Stage Switch] {switch_reason}")

            legacy_best = None
            if len(self.train_Y) > 0:
                best_idx = self.train_Y.argmax()
                best_p = self.train_X[best_idx]
                best_v = -self.train_Y.max().item()
                print(f"    💾 [Force Save] Finalizing Stage {self.current_stage}...")
                self._save_stage_checkpoint(best_p, str(active_groups), best_v)
                legacy_best = best_p.clone()

            print(f"🚀 Entering Stage {self.current_stage + 1}...")
            if self.current_stage + 1 > self.current_stage:
                print(f"    🧹 [Memory Reset] Clearing history...")
                self.train_X = torch.empty(0, PARAM_DIM, dtype=DTYPE, device=DEVICE)
                self.train_Y = torch.empty(0, 1, dtype=DTYPE, device=DEVICE)

            self.current_stage += 1
            print(f"    🔄 Re-initializing samples...")
            self.init_samples(base_params=legacy_best)
            self.iteration_count = 0
            self.best_stage_rms = 100.0
            print(f"🚀 ===================================================\n")
            return

        print(
            f"🔄 Iter {self.iteration_count}/{max_iter} | Stage {self.current_stage} {active_groups} | Best RMS: {self.best_stage_rms:.2f}%")

        idx_tensor = torch.tensor(self.active_indices, dtype=torch.long, device=DEVICE)
        sub_train_X = self.train_X.index_select(1, idx_tensor)
        if len(self.train_Y) == 0: return
        model = create_gp_model(sub_train_X, self.train_Y, use_warping=USE_INPUT_WARPING)

        if hasattr(model.covar_module, 'base_kernel'):
            ls = model.covar_module.base_kernel.lengthscale.squeeze().detach()
            sens = 1.0 / (ls + 1e-6);
            sens = sens / sens.max()
            print(f"📊 [Sensitivity] Top Params:")
            top_v, top_i = torch.topk(sens, k=min(5, len(sens)))
            for rank, (score, i) in enumerate(zip(top_v, top_i)):
                print(f"    {PARAM_NAMES[self.active_indices[i]]:<8}: {score:.4f} {'█' * int(score * 10)}")

        TR_BATCH_SIZE = 2  # 关键设定

        def _worker_acq(tr):
            center_sub = tr.center[idx_tensor]
            if hasattr(model.covar_module, 'base_kernel'):
                ls = model.covar_module.base_kernel.lengthscale.squeeze().detach()
            else:
                ls = torch.ones(len(self.active_indices), device=DEVICE)

            weights = self.calculate_anisotropic_weights(ls, model)
            tr_lb = center_sub - (tr.length / weights) / 2.0
            tr_ub = center_sub + (tr.length / weights) / 2.0
            glb_lb, glb_ub = self.sdr_lb[idx_tensor], self.sdr_ub[idx_tensor]

            comb_lb = torch.clamp(torch.max(tr_lb, glb_lb), 0.0, 1.0)
            comb_ub = torch.clamp(torch.min(tr_ub, glb_ub), 0.0, 1.0)

            acq = qLogExpectedImprovement(model, best_f=self.train_Y.max())
            try:
                # [修正 1] q=2，生成两个点
                cand, _ = optimize_acqf(acq, bounds=torch.stack([comb_lb, comb_ub]), q=TR_BATCH_SIZE,
                                        num_restarts=5, raw_samples=256, options={"batch_limit": 5, "maxiter": 50})
            except:
                # [修正 1] 失败时也要生成 2 个点
                cand = torch.rand(TR_BATCH_SIZE, len(self.active_indices), device=DEVICE)
            return cand

        with ThreadPoolExecutor(max_workers=4) as executor:
            cands_sub_list = list(executor.map(_worker_acq, self.trust_regions))

        cands_full_list = [self._embed_to_full(c) for c in cands_sub_list]
        candidates = torch.cat(cands_full_list)

        print(f"    🚀 [Parallel] Running {len(candidates)} simulations (4 TRs x 2 Batch)...")
        valid_X, valid_Y = [], []

        def _worker_sim(cand):
            passed, pen = self.gatekeeper.screen(cand, gp_model=model, current_stage=self.current_stage,
                                                 active_indices=self.active_indices)
            if not passed: return {'passed': False, 'val': pen, 'cand': cand}
            res = self.driver.run_multidelity(cand, fidelity='high', active_tasks=active_groups)
            return {'passed': True, 'loss': res['loss'], 'rms': res['rms'], 'cand': cand}

        with ThreadPoolExecutor(max_workers=8) as executor:
            cand_inputs = [c for c in candidates]
            sim_results = list(executor.map(_worker_sim, cand_inputs))

        # [Step D] 更新与打印
        for i, res in enumerate(sim_results):
            if not res['passed']:
                valid_X.append(res['cand']);
                valid_Y.append(res['val'])
            else:
                valid_X.append(res['cand']);
                valid_Y.append(-res['loss'])
                if res['rms'] < self.best_stage_rms: self.best_stage_rms = res['rms']
                # [修正 2] 正确归属 TR 和 Batch ID
                tr_idx = i // TR_BATCH_SIZE
                batch_id = i % TR_BATCH_SIZE
                print(
                    f"    [Sim] {self.trust_regions[tr_idx].role} (Batch {batch_id}): Loss={res['loss']:.4f} [RMS={res['rms']:.2f}%]")

        if len(valid_X) > 0:
            X_new = torch.stack(valid_X)
            Y_new = torch.stack([y if torch.is_tensor(y) else torch.tensor(y, device=DEVICE) for y in valid_Y]).view(-1,
                                                                                                                     1)
            self.train_X = torch.cat([self.train_X, X_new])
            self.train_Y = torch.cat([self.train_Y, Y_new])

            if -Y_new.max().item() < current_best_loss:
                best_idx = self.train_Y.argmax()
                self._save_stage_checkpoint(self.train_X[best_idx], str(active_groups), -self.train_Y.max().item())

            # [修正 3] 批量切片更新
            for i, tr in enumerate(self.trust_regions):
                start = i * TR_BATCH_SIZE
                end = start + TR_BATCH_SIZE
                tr_y_batch = Y_new[start:end]
                tr_x_batch = X_new[start:end]

                tr.update(tr_y_batch)
                if tr_y_batch.max().item() > tr.center_y_val:
                    local_best = tr_y_batch.argmax()
                    tr.center = tr_x_batch[local_best]
                    tr.center_y_val = tr_y_batch[local_best].item()
                    # =========================================================
                    # [新增] 👑 强制 Ace (TR-0) 同步全局最优 (Global Sync)
                    # 逻辑：如果 Scout 发现了比 Ace 更好的点，Ace 必须马上搬过去！
                    # =========================================================
                    global_best_idx = self.train_Y.argmax()
                    global_best_val = self.train_Y.max().item()
                    ace_tr = self.trust_regions[0]  # 假定 TR-0 永远是 Ace

                    # 只有当全局最优比 Ace 当前中心更好时才搬家
                    if global_best_val > ace_tr.center_y_val + 1e-6:
                        print(
                            f"    🏳️ [Sync] Ace (TR-0) is relocating to Scout's discovery! (Loss: {-global_best_val:.4f})")
                        ace_tr.center = self.train_X[global_best_idx].clone()
                        ace_tr.center_y_val = global_best_val

                        # [策略] Ace 搬家后，应该重置为精细搜索模式
                        ace_tr.length = 0.1  # 恢复小步长，开始精修
                        ace_tr.success_counter = 0
                        ace_tr.failure_counter = 0

    def _warmup_for_stage(self, *args, **kwargs):
        pass