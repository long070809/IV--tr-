# =================================================================
# [核心逻辑] 优化迭代 STEP (完整修复版：加速+RMS+敏感度)
# =================================================================
def step(self):
    self.iteration_count += 1

    # 1. 定义阶段任务映射
    stage_tasks = {
        1: ['cv_macro'],
        2: ['long'],
        3: ['short'],
        4: ['narrow'],
        5: ['small'],
        6: None  # Global
    }

    # 获取当前阶段的目标 RMS 和 最大迭代次数
    target_rms = STAGE_THRESHOLDS.get(self.current_stage, 10.0)
    max_iter = STAGE_MAX_ITERS.get(self.current_stage, 200)

    # 确保最佳 RMS 记录存在
    if not hasattr(self, 'best_stage_rms'): self.best_stage_rms = 100.0

    # 获取当前最佳 Loss (用于显示)
    if len(self.train_Y) > 0:
        current_best_loss = -self.train_Y.max().item()
    else:
        current_best_loss = float('inf')

    # ---------------------------------------------------------
    # 3. 判断是否需要切换阶段
    # ---------------------------------------------------------
    switch_reason = ""
    next_stage = self.current_stage

    # 逻辑 A: 达标切换 (看 RMS)
    if self.best_stage_rms < target_rms and self.current_stage < 6:
        switch_reason = f"🎯 Target Met (RMS {self.best_stage_rms:.2f}% < {target_rms}%)"
        next_stage = self.current_stage + 1

    # 逻辑 B: 超时切换 (看 max_iter)
    elif self.iteration_count >= max_iter and self.current_stage < 6:
        switch_reason = f"⏰ Timeout (Iter {self.iteration_count} >= {max_iter})"
        next_stage = self.current_stage + 1

    # ---------------------------------------------------------
    # 4. 执行切换逻辑 (含 SPSA 预热)
    # ---------------------------------------------------------
    if switch_reason:
        print(f"\n🚀 ===================================================")
        print(f"🚀 [Stage Switch] {switch_reason}")
        print(f"🚀 Entering Stage {next_stage}...")

        # [关键] 无论何种原因切换，重置 RMS 记录
        self.best_stage_rms = 100.0

        if next_stage > self.current_stage:
            # 1. 抢救遗产
            current_best_idx = self.train_Y.argmax()
            legacy_best_params = self.train_X[current_best_idx].clone()

            print(f"    🧹 [Memory Reset] Clearing history from Stage {self.current_stage}...")

            # 2. 销毁历史
            self.train_X = torch.empty(0, PARAM_DIM, dtype=DTYPE, device=DEVICE)
            self.train_Y = torch.empty(0, 1, dtype=DTYPE, device=DEVICE)
            self.ema_sensitivity = None  # 重置敏感度

            # 3. SPSA 预热
            self._warmup_for_stage(
                next_stage,
                n_pairs=3,
                override_base_params=legacy_best_params
            )

        # 更新状态
        self.current_stage = next_stage
        self._init_trust_regions()
        self.iteration_count = 0  # 重置计数器

        # 刷新 Best Loss
        if len(self.train_Y) > 0:
            current_best_loss = -self.train_Y.max().item()
        else:
            current_best_loss = float('inf')

        print(f"🚀 ===================================================\n")

    # 5. 显示当前状态
    current_tasks = stage_tasks.get(self.current_stage, None)
    task_disp = str(current_tasks) if current_tasks else '[Global]'

    print(
        f"🔄 Iter {self.iteration_count}/{max_iter} | Stage {self.current_stage} {task_disp} | Loss: {current_best_loss:.4f} | Best RMS: {self.best_stage_rms:.2f}%")

    # =========================================================
    # ✂️ [优化加速] 滚动窗口裁剪 (Rolling Window)
    # =========================================================
    MAX_GP_SAMPLES = 60  # 限制 GP 只看 60 个点，速度起飞！

    if len(self.train_X) > MAX_GP_SAMPLES:
        n_keep_best = 10
        n_keep_recent = MAX_GP_SAMPLES - n_keep_best

        # 1. 找最好的点
        _, top_indices = torch.topk(self.train_Y.view(-1), k=n_keep_best)

        # 2. 找最新的点
        total_len = len(self.train_Y)
        recent_indices = torch.arange(total_len - n_keep_recent, total_len, device=DEVICE)

        # 3. 合并并去重
        keep_indices = torch.cat([top_indices, recent_indices])
        keep_indices = torch.unique(keep_indices)

        window_X = self.train_X.index_select(0, keep_indices)
        window_Y = self.train_Y.index_select(0, keep_indices)
    else:
        window_X = self.train_X
        window_Y = self.train_Y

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
        else:
            print(f"⚠️ Warning: Group '{name}' not found in PARAM_GROUPS!")

    active_indices = sorted(list(set(active_indices)))
    if not active_indices:
        print("❌ Error: No active parameters found!")
        return

    idx_tensor = torch.tensor(active_indices, dtype=torch.long, device=DEVICE)

    # [修改] 使用窗口数据训练 GP
    sub_train_X = window_X.index_select(1, idx_tensor)

    if len(window_Y) > 0:
        model = create_gp_model(sub_train_X, window_Y, use_warping=USE_INPUT_WARPING)
    else:
        return

    # =========================================================
    # 🕵️‍♂️ [可视化探针] 打印参数灵敏度 (Top 5)
    # =========================================================
    if hasattr(model.covar_module, 'base_kernel') and hasattr(model.covar_module.base_kernel, 'lengthscale'):
        ls = model.covar_module.base_kernel.lengthscale.squeeze().detach()
        # 权重 = 1 / lengthscale (权重越大越重要)
        sensitivity_score = 1.0 / (ls + 1e-6)
        sensitivity_score = sensitivity_score / sensitivity_score.max()

        # 排序：找出 Top 5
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
        # 获取 Lengthscales
        if hasattr(model.covar_module, 'base_kernel') and hasattr(model.covar_module.base_kernel, 'lengthscale'):
            sub_lengthscales = model.covar_module.base_kernel.lengthscale.squeeze().detach().clone()
        else:
            sub_lengthscales = torch.ones(len(active_indices), device=DEVICE)

        # 计算各向异性权重
        sub_weights = self.calculate_anisotropic_weights(sub_lengthscales, model, sub_train_X)

        # 定义子空间信赖域
        center_full = tr.center
        center_sub = center_full.index_select(0, idx_tensor)
        tr_lb_sub = center_sub - (tr.length * sub_weights) / 2.0
        tr_ub_sub = center_sub + (tr.length * sub_weights) / 2.0

        # SDR 边界
        sdr_lb_sub = self.sdr_lb.index_select(0, idx_tensor)
        sdr_ub_sub = self.sdr_ub.index_select(0, idx_tensor)

        combined_lb = torch.max(tr_lb_sub, sdr_lb_sub)
        combined_ub = torch.min(tr_ub_sub, sdr_ub_sub)
        combined_lb = torch.clamp(combined_lb, 0.0, 1.0)
        combined_ub = torch.clamp(combined_ub, 0.0, 1.0)

        # 优化采集函数
        acq = qLogExpectedImprovement(model, best_f=window_Y.max())  # 注意：这里最好也用 window_Y.max()
        try:
            X_cand_sub, _ = optimize_acqf(
                acq,
                bounds=torch.stack([combined_lb, combined_ub]),
                q=BATCH_SIZE,
                num_restarts=5,
                raw_samples=256,
                options={"batch_limit": 5, "maxiter": 200}
            )
        except Exception as e:
            # print(f"    ⚠️ Acq Optimization Failed. Using Random.")
            X_cand_sub = torch.rand(BATCH_SIZE, len(active_indices), device=DEVICE)

        # 重建全维向量
        X_cand_full = center_full.repeat(len(X_cand_sub), 1).clone()
        for i, col_idx in enumerate(active_indices):
            X_cand_full[:, col_idx] = X_cand_sub[:, i]

        candidates = torch.cat([candidates, X_cand_full])

    # =========================================================
    # [Step C] 精细仿真
    # =========================================================
    valid_X = []
    valid_Y = []

    for i, cand in enumerate(candidates):
        # Gatekeeper
        passed, penalty = self.gatekeeper.screen(cand, gp_model=model, current_stage=self.current_stage,
                                                 active_indices=active_indices)
        if not passed:
            valid_X.append(cand)
            valid_Y.append(penalty)
            continue

        # Run Sim
        result = self.driver.run_multidelity(cand, fidelity='high', active_tasks=current_tasks)
        real_loss = result['loss']
        real_rms = result['rms']  # 获取 RMS

        valid_X.append(cand)
        valid_Y.append(-real_loss)

        # 更新最佳 RMS
        if real_rms < self.best_stage_rms:
            self.best_stage_rms = real_rms

        print(f"    [Sim] Cand {i}: Loss={real_loss:.4f} [RMS={real_rms:.2f}%]")

    # =========================================================
    # [Step D] 更新数据与保存
    # =========================================================
    if len(valid_X) > 0:
        prev_best = -self.train_Y.max().item() if len(self.train_Y) > 0 else float('inf')

        X_new = torch.stack(valid_X)
        Y_vals = [y if torch.is_tensor(y) else torch.tensor(y, device=DEVICE) for y in valid_Y]
        Y_new = torch.stack(Y_vals).view(-1, 1)

        self.train_X = torch.cat([self.train_X, X_new])
        self.train_Y = torch.cat([self.train_Y, Y_new])

        # 检查是否打破纪录 (Loss)
        current_best = -self.train_Y.max().item()
        if current_best < prev_best:
            best_idx = self.train_Y.argmax()
            best_params = self.train_X[best_idx]

            # 获取 Stage Name 用于保存
            stage_name_map = {1: 'cv_macro', 2: 'long', 3: 'short', 4: 'narrow', 5: 'small'}
            current_task_name = stage_name_map.get(self.current_stage, 'global')

            self._save_stage_checkpoint(best_params, current_task_name, current_best)

        # 更新信赖域
        for tr in self.trust_regions:
            tr.update(Y_new)
            if Y_new.max().item() > tr.center_y_val:
                best_idx_batch = Y_new.argmax()
                tr.center = X_new[best_idx_batch]
                tr.center_y_val = Y_new.max().item()