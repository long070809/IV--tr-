# -*- coding: utf-8 -*-
import os
import torch
import numpy as np
import re
from pathlib import Path
from scipy.stats import qmc
from concurrent.futures import ThreadPoolExecutor
import cma  # <--- 核心变更：引入官方 CMA 库

# [环境设置]
os.environ["OMP_NUM_THREADS"] = "1"

# 导入配置和模块
from config.turbo_settings import *
from optimizer.surrogate import create_gp_model
from optimizer.gatekeeper import Gatekeeper
from config.device_setup import PARAM_MODULES, PARAM_NAMES, PARAM_BOUNDS_DICT
from botorch.acquisition import qLogExpectedImprovement
from botorch.optim import optimize_acqf

# -------------------------------------------------------------------------
# 全局辅助
# -------------------------------------------------------------------------
PARAM_NAME_TO_IDX = {name: i for i, name in enumerate(PARAM_NAMES)}
PARAM_GROUPS = {}
for module_name, params_dict in PARAM_MODULES.items():
    indices = [PARAM_NAME_TO_IDX[p] for p in params_dict.keys()]
    PARAM_GROUPS[module_name] = indices

# [配置] 阶段切换阈值
STAGE_SWARM_THRESHOLDS = {
    1: 20.0,
    2: 15.0,
    3: 15.0,
    4: 10.0,
    5: 5.0
}


# =========================================================================
# TurboState 定义 (信赖域状态)
# =========================================================================
class TurboState:
    def __init__(self, dim, center):#保存一个信赖域的状态（长度、成功/失败计数、中心值、角色、focus 子空间等）
        self.dim = dim
        self.center = center
        self.length = 0.25
        self.length_min = 0.5 ** 7
        self.length_max = 1.6
        self.failure_counter = 0
        self.success_counter = 0
        self.center_y_val = -float("inf")
        self.role = "General"
        self.focus_indices = None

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

        if self.length < self.length_min: self.length = 0.1


# =========================================================================
# TurboAgent 主类
# =========================================================================
class TurboAgent:
    def __init__(self, spice_driver):
        self.driver = spice_driver
        self.gatekeeper = Gatekeeper(spice_driver)

        # 核心数据
        self.train_X = torch.empty(0, PARAM_DIM, dtype=DTYPE, device=DEVICE)
        self.train_Y = torch.empty(0, 1, dtype=DTYPE, device=DEVICE)
        self.trust_regions = []

        # 边界
        self.sdr_lb = torch.zeros(PARAM_DIM, dtype=DTYPE, device=DEVICE)
        self.sdr_ub = torch.ones(PARAM_DIM, dtype=DTYPE, device=DEVICE)

        # 状态
        self.active_indices = list(range(PARAM_DIM))
        self.stage_base_params = None
        self.current_stage = 1
        self.iteration_count = 0
        self.best_stage_rms = 100.0

        # 战术模式: "evolution" (Phase 1) -> "swarm" (Phase 2)
        self.tactics_mode = "evolution"
        self.swarm_round_counter = 0

        # CMA-ES 实例
        self.cma_es = None

    # ... [辅助函数保持不变] ...
    def _embed_to_full(self, x_sub):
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
        if not Path(MODEL_CARD_PATH).exists():
            return torch.full((PARAM_DIM,), 0.5, dtype=DTYPE, device=DEVICE)
        content = Path(MODEL_CARD_PATH).read_text(encoding='utf-8', errors='ignore')
        initial_norm_vals = []
        for name in PARAM_NAMES:
            lb, ub = PARAM_BOUNDS_DICT.get(name, (0.0, 1.0))
            pattern = re.compile(fr"(?:^|\s|\+){name}\s*=\s*([-+]?[\d\.]+([eE][-+]?\d+)?)", re.IGNORECASE)
            match = pattern.search(content)
            if match:
                phys_val = float(match.group(1))
                norm_val = (phys_val - lb) / (ub - lb) if ub > lb + 1e-9 else 0.5
                norm_val = max(0.0, min(1.0, norm_val))
            else:
                norm_val = 0.5
            initial_norm_vals.append(norm_val)
        return torch.tensor(initial_norm_vals, dtype=DTYPE, device=DEVICE)

    # ASPA 占位
    def _run_aspa_analysis(self, center_params):
        print(f"    🔬 [ASPA] Stage-wise Sensitivity (finite difference)...")
        stage_map = {1: ['cv_macro'], 2: ['long'], 3: ['short'], 4: ['narrow'], 5: ['small']}
        curr_s = int(self.current_stage)
        active_groups = stage_map.get(curr_s, [])

        candidate_indices = []
        for grp in active_groups:
            if grp in PARAM_GROUPS: candidate_indices.extend(PARAM_GROUPS[grp])
        candidate_indices = sorted(list(set(candidate_indices)))

        if not candidate_indices: candidate_indices = list(range(PARAM_DIM))
        print(f"       🎯 Focusing on {len(candidate_indices)} params in groups {active_groups}")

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

        sensitivity = torch.zeros(PARAM_DIM, device=DEVICE)
        for k, j in enumerate(param_for_pair):
            l_p = loss_results[2 * k];
            l_m = loss_results[2 * k + 1]
            dy = abs(l_p - l_m)
            sensitivity[j] = dy / (2 * c_step)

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

        n_limit = 10
        if max_sens < 1e-9:
            print("    ⚠️ [ASPA] All sensitivities ~ 0, fallback to all stage params.")
            self.active_indices = candidate_indices
        else:
            top_k = min(n_limit, len(candidate_indices))
            top_local_idx = sorted_local_idx[:top_k]
            self.active_indices = [candidate_indices[i] for i in top_local_idx]
            self.active_indices.sort()

        active_sensitivity = sensitivity[self.active_indices]
        if active_sensitivity.mean() > 1e-9:
            self.aspa_weights = active_sensitivity / active_sensitivity.mean()
        else:
            self.aspa_weights = torch.ones(len(self.active_indices), device=DEVICE)
        self.aspa_weights = torch.clamp(self.aspa_weights, 0.3, 3.0)

        print(
            f"    ✂️ [Active Subspace] Selected {len(self.active_indices)} from {len(candidate_indices)} stage params.")
        print(f"       Active: {[PARAM_NAMES[i] for i in self.active_indices]}")

    def calculate_anisotropic_weights(self, ls, model):
        ard = 1.0 / (ls + 1e-6)
        return torch.clamp(ard / ard.mean(), 0.2, 4.0)

    # =========================================================
    # [Tactics 1] Phase 1: 进化策略 (Using Official CMA Lib)
    # =========================================================
    def _step_evolution(self):
        """
        执行一轮 CMA-ES 迭代 (调用 cma 库).
        """
        # 1. 初始化优化器 (Lazy Init)
        if self.cma_es is None:
            n_dim = len(self.active_indices)

            # 确定初始点
            if len(self.train_X) > 0:
                best_idx = self.train_Y.argmax()
                # 注意：转为 numpy 且只取 active 维度
                x0 = self.train_X[best_idx, self.active_indices].cpu().numpy()
                x0 = x0 + np.random.normal(0, 0.1, size=n_dim)
                x0 = np.clip(x0, 0.2, 0.8)
            else:
                x0 = 0.5 * np.ones(n_dim)

            # 配置 CMA
            # popsize 至少为 8，以利用你的 8 核并发
            pop_size = 16

            print(f"    🧬 [CMA-ES] Initializing... (Dim={n_dim}, PopSize={pop_size})")

            self.cma_es = cma.CMAEvolutionStrategy(x0, 0.2, {
                'bounds': [0, 1],  # 在归一化空间 [0,1] 进化
                'popsize': pop_size,
                'verbose': -9,  # 减少控制台输出
                'maxiter': 50  #
            })

        # 2. Ask: 生成种群 (归一化空间)
        # cma.ask() 返回的是 list of lists
        if self.cma_es.stop():
            print(f"    ⚠️ [CMA-ES] Stagnated! Restarting evolution...")
            self.cma_es = None
            self._step_evolution()  # 递归调用自己重新开始
            return
        candidates_list = self.cma_es.ask()

        # 转为 Tensor 并映射到物理边界 (sdr_lb ~ sdr_ub)
        # 因为我们是在 Trust Region 内进化的
        pop_sub_tensor = torch.tensor(np.array(candidates_list), dtype=DTYPE, device=DEVICE)

        # Clip 一下防止微小越界
        pop_sub_tensor = torch.clamp(pop_sub_tensor, 0.0, 1.0)

        # 映射到 SDR 物理范围
        lb_active = self.sdr_lb[self.active_indices]
        ub_active = self.sdr_ub[self.active_indices]
        pop_sub_mapped = lb_active + pop_sub_tensor * (ub_active - lb_active)

        pop_full = self._embed_to_full(pop_sub_mapped)

        # 3. Eval: 并行仿真
        print(f"    🧬 [CMA-ES] Gen {self.iteration_count} | Evaluating {len(pop_full)} candidates...")
        active_groups = {1: ['cv_macro'], 2: ['long'], 3: ['short'], 4: ['narrow'], 5: ['small']}.get(
            int(self.current_stage), [])

        def _worker_sim(cand):
            res = self.driver.run_multidelity(cand, fidelity='high', active_tasks=active_groups)
            return {'loss': res['loss'], 'rms': res['rms'], 'cand': cand}

        with ThreadPoolExecutor(max_workers=8) as executor:
            sim_results = list(executor.map(_worker_sim, pop_full))

        # 4. Tell: 更新策略
        # CMA 需要最小化 Loss (我们用 RMS 作为 fitness)
        # 注意：cma.tell 接受 fitness list
        fitness_list = []
        valid_X = [];
        valid_Y = []
        gen_min_rms = 100.0

        for res in sim_results:
            fitness_list.append(res['rms'])  # CMA 最小化 RMS

            valid_X.append(res['cand'])
            valid_Y.append(-res['loss'])

            if res['rms'] < gen_min_rms: gen_min_rms = res['rms']
            if res['rms'] < self.best_stage_rms: self.best_stage_rms = res['rms']

        self.cma_es.tell(candidates_list, fitness_list)

        # 存入历史
        X_new = torch.stack(valid_X)
        Y_new = torch.tensor(valid_Y, dtype=DTYPE, device=DEVICE).view(-1, 1)
        self.train_X = torch.cat([self.train_X, X_new])
        self.train_Y = torch.cat([self.train_Y, Y_new])

        print(f"       Gen Best: {gen_min_rms:.2f}% | Global Best: {self.best_stage_rms:.2f}%")

        # [关键优化 3] 僵局检测与强制重启
        # 如果连续 5 代 Best RMS 都没有明显变化，且当前 sigma 已经很小了，强制重启
        # 或者 这一代最差的 fitness 和最好的差不多 (种群丧失多样性)
        if (max(fitness_list) - min(fitness_list) < 0.5) and (gen_min_rms > 20.0):
            print(f"    ⚠️ [CMA-ES] Population collapsed but target not met. Triggering Restart!")
            self.cma_es = None  # 下一轮 step 会重新 init

    # =========================================================
    # [Tactics 2] Phase 2: 混合编队 Swarm
    # =========================================================
    def _deploy_swarm_tactics(self):
        """Mixed Squad Swarm: 2 Commander + 2 Specialists"""
        if len(self.train_Y) == 0: return
        print(f"\n⚡⚡ [Swarm Round {self.swarm_round_counter}] Strategy: Mixed Squad (2 Global + 2 Subspace)")

        best_idx = self.train_Y.argmax()
        center = self.train_X[best_idx]
        best_val = self.train_Y[best_idx]

        self.trust_regions = []

        # 1. 部署 Commanders
        self._deploy_tr(center, best_val, "Cmdr-A", 0.05).focus_indices = None
        self._deploy_tr(center, best_val, "Cmdr-B", 0.15).focus_indices = None

        # 2. 部署 Specialists (轮询)
        n_active = len(self.active_indices)
        split1 = n_active // 3;
        split2 = 2 * n_active // 3
        groups = [self.active_indices[:split1], self.active_indices[split1:split2], self.active_indices[split2:]]

        idx_1 = self.swarm_round_counter % 3
        idx_2 = (self.swarm_round_counter + 1) % 3

        tr_s1 = self._deploy_tr(center, best_val, f"Spec-{idx_1}", 0.2)
        tr_s1.focus_indices = groups[idx_1]

        tr_s2 = self._deploy_tr(center, best_val, f"Spec-{idx_2}", 0.2)
        tr_s2.focus_indices = groups[idx_2]

        self.swarm_round_counter += 1

    def _deploy_tr(self, center, score, role, length):
        tr = TurboState(PARAM_DIM, center)
        tr.center_y_val = score.item() if torch.is_tensor(score) else score
        tr.length = length;
        tr.role = role
        self.trust_regions.append(tr)
        return tr

    # =========================================================
    # [Init]
    # =========================================================
    def init_samples(self, base_params=None):
        print(f"🚀 [Init] Initializing Hybrid Agent (CMA-ES -> Swarm)...")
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

        # 重置 CMA-ES
        self.tactics_mode = "evolution"
        self.cma_es = None
        # 不需要手动跑 Sobol 了，step() 里的 CMA-ES 会自动处理第一代
        self.train_X = torch.empty(0, PARAM_DIM, dtype=DTYPE, device=DEVICE)
        self.train_Y = torch.empty(0, 1, dtype=DTYPE, device=DEVICE)

    # =========================================================
    # [Step]
    # =========================================================
    def step(self):
        self.iteration_count += 1

        # 1. 检查 Stage 结束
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
            active_groups = {1: ['cv_macro'], 2: ['long'], 3: ['short'], 4: ['narrow'], 5: ['small']}.get(
                int(self.current_stage), [])
            legacy_best = None
            if len(self.train_Y) > 0:
                best_idx = self.train_Y.argmax()
                best_p = self.train_X[best_idx]
                best_v = -self.train_Y.max().item()
                self._save_stage_checkpoint(best_p, str(active_groups), best_v)
                legacy_best = best_p.clone()

            print(f"🚀 Entering Stage {self.current_stage + 1}...")
            if self.current_stage + 1 > self.current_stage:
                self.train_X = torch.empty(0, PARAM_DIM, dtype=DTYPE, device=DEVICE)
                self.train_Y = torch.empty(0, 1, dtype=DTYPE, device=DEVICE)

            self.current_stage += 1
            self.init_samples(base_params=legacy_best)
            self.iteration_count = 0
            self.best_stage_rms = 100.0
            print(f"🚀 ===================================================\n")
            return

        # 2. 检查 Phase 切换 (Evolution -> Swarm)
        swarm_threshold = STAGE_SWARM_THRESHOLDS.get(self.current_stage, 20.0)

        if self.tactics_mode == "evolution":
            if self.best_stage_rms < swarm_threshold:
                print(f"🎉 [Evolution Success] Threshold Met ({self.best_stage_rms:.2f}%). Switching to Swarm.")
                self.tactics_mode = "swarm"
                self.swarm_round_counter = 0
                self._deploy_swarm_tactics()
            else:
                # 还在找路，跑 CMA-ES
                self._step_evolution()
                return  # 进化阶段不需要跑下面的 GP 逻辑

        # 3. Swarm 模式 (GP + Mixed Squad)
        if self.tactics_mode == "swarm":
            active_groups = {1: ['cv_macro'], 2: ['long'], 3: ['short'], 4: ['narrow'], 5: ['small']}.get(
                int(self.current_stage), [])
            self._deploy_swarm_tactics()  # 每轮刷新

            # GP 建模
            idx_tensor = torch.tensor(self.active_indices, dtype=torch.long, device=DEVICE)
            sub_train_X = self.train_X.index_select(1, idx_tensor)
            if USE_ANN_SURROGATE:
                model = create_ann_model(sub_train_X, self.train_Y)
            else:
                model = create_gp_model(sub_train_X, self.train_Y)



            # 打印 Sensitivity
            if hasattr(model.covar_module, 'base_kernel'):
                ls = model.covar_module.base_kernel.lengthscale.squeeze().detach()
                sens = 1.0 / (ls + 1e-6);
                sens = sens / sens.max()
                print(f"📊 [Sensitivity] Top Params:")
                top_v, top_i = torch.topk(sens, k=min(5, len(sens)))
                for rank, (score, i) in enumerate(zip(top_v, top_i)):
                    print(f"    {PARAM_NAMES[self.active_indices[i]]:<8}: {score:.4f} {'█' * int(score * 10)}")

            # 生成候选点
            TR_BATCH_SIZE = 2

            def _worker_acq(tr):
                center_sub = tr.center[idx_tensor]
                if hasattr(model.covar_module, 'base_kernel'):
                    ls = model.covar_module.base_kernel.lengthscale.squeeze().detach()
                    weights = self.calculate_anisotropic_weights(ls, model)
                else:
                    weights = torch.ones(len(self.active_indices), device=DEVICE)

                curr_len = tr.length
                tr_lb = center_sub - (curr_len / weights) / 2.0
                tr_ub = center_sub + (curr_len / weights) / 2.0
                glb_lb, glb_ub = self.sdr_lb[idx_tensor], self.sdr_ub[idx_tensor]
                comb_lb = torch.clamp(torch.max(tr_lb, glb_lb), 0.0, 1.0)
                comb_ub = torch.clamp(torch.min(tr_ub, glb_ub), 0.0, 1.0)

                mask = None
                if tr.focus_indices is not None:
                    rel_focus_indices = [self.active_indices.index(idx) for idx in tr.focus_indices if
                                         idx in self.active_indices]
                    mask = torch.zeros(len(self.active_indices), dtype=torch.bool, device=DEVICE)
                    mask[rel_focus_indices] = True
                    comb_lb[~mask] = center_sub[~mask]
                    comb_ub[~mask] = center_sub[~mask]

                acq = qLogExpectedImprovement(model, best_f=self.train_Y.max())
                try:
                    # Swarm 模式下增加搜索力度
                    n_restarts = 8 if tr.focus_indices is None else 2
                    raw_samps = 256 if tr.focus_indices is None else 64
                    n_iters = 40 if tr.focus_indices is None else 20

                    cand, _ = optimize_acqf(acq, bounds=torch.stack([comb_lb, comb_ub]), q=TR_BATCH_SIZE,
                                            num_restarts=n_restarts, raw_samples=raw_samps,
                                            options={"batch_limit": 2, "maxiter": n_iters})
                except:
                    cand = torch.rand(TR_BATCH_SIZE, len(self.active_indices), device=DEVICE)
                    cand = comb_lb + cand * (comb_ub - comb_lb)

                # 锁定参数回填
                if tr.focus_indices is not None:
                    for k in range(TR_BATCH_SIZE): cand[k, ~mask] = center_sub[~mask]

                # 防撞
                if TR_BATCH_SIZE >= 2:
                    dist = torch.norm(cand[0] - cand[1])
                    if dist < 0.01:
                        perturb = (torch.rand_like(cand[1]) - 0.5) * 0.2 * curr_len
                        cand[1] = torch.clamp(cand[1] + perturb, comb_lb, comb_ub)
                        if tr.focus_indices is not None: cand[1, ~mask] = center_sub[~mask]
                return cand

            # 并行生成 & 仿真
            with ThreadPoolExecutor(max_workers=4) as executor:
                cands_sub = list(executor.map(_worker_acq, self.trust_regions))
            cands_full = [self._embed_to_full(c) for c in cands_sub]
            candidates = torch.cat(cands_full)

            print(f"    🚀 [Swarm] Running {len(candidates)} simulations (Mixed Squad)...")

            def _worker_sim(cand):
                res = self.driver.run_multidelity(cand, fidelity='high', active_tasks=active_groups)
                return {'passed': True, 'loss': res['loss'], 'rms': res['rms'], 'cand': cand}

            with ThreadPoolExecutor(max_workers=8) as executor:
                sim_results = list(executor.map(_worker_sim, candidates))

            # 更新结果
            valid_X = [];
            valid_Y = []
            for i, res in enumerate(sim_results):
                valid_X.append(res['cand']);
                valid_Y.append(-res['loss'])
                if res['rms'] < self.best_stage_rms: self.best_stage_rms = res['rms']
                tr_idx = i // TR_BATCH_SIZE
                print(f"    [Sim] {self.trust_regions[tr_idx].role}: Loss={res['loss']:.4f} [RMS={res['rms']:.2f}%]")

            if len(valid_X) > 0:
                X_new = torch.stack(valid_X)
                Y_new = torch.tensor(valid_Y, dtype=DTYPE, device=DEVICE).view(-1, 1)
                self.train_X = torch.cat([self.train_X, X_new])
                self.train_Y = torch.cat([self.train_Y, Y_new])

                # 强制同步 Global Best (Mixed Swarm 核心)
                global_best_val = self.train_Y.max().item()
                best_pos = self.train_X[self.train_Y.argmax()]
                for tr in self.trust_regions:
                    if global_best_val > tr.center_y_val + 1e-6:
                        tr.center = best_pos.clone()
                        tr.center_y_val = global_best_val

    def _warmup_for_stage(self, *args, **kwargs):
        pass