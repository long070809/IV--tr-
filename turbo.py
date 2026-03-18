#qucb采样：
'''
    def _propose_for_tr(self, tr, center):
        n_cands = tr.batch_size

        # 为了稳定，强制把 ARD 替换成了全 1 权重
        weights = torch.ones(self.dim, device=DEVICE, dtype=DTYPE)

        tr_lb = torch.clamp(center - weights * tr.length / 2.0, 0.0, 1.0)
        tr_ub = torch.clamp(center + weights * tr.length / 2.0, 0.0, 1.0)

        acq = qUpperConfidenceBound(
            model=self.model,
            beta=0.5,  # 🌟 关键参数：0.1 代表极其贪婪，优先相信均值去寻找 Loss 最低点
            sampler=None,
        )

        cand, _ = optimize_acqf(
            acq_function=acq,
            bounds=torch.stack([tr_lb, tr_ub]),
            q=n_cands,
            num_restarts=10,
            raw_samples=512,
            options={"maxiter": 100},

        )
        return cand
'''


    "short": {
        #dvt0", "dvt1", "lpe0","lpeb","cdsc","cdscb， "rdsw", "lu0", "prwg","prwb","lint" "dsub","eta0","etab""lvsat", "la0", "lags", "drout","pclm"
        #"dvt0":    (0, 10),  # Nom: 13.54 [cite: 775]
        "dvt0":    (0, 2.91),
        "dvt1":    (0.4, 1.2),         # Nom: 0.585 [cite: 775]
        "dvt2":    (-0.01, 0.04),       # Nom: 0.024 [cite: 776] (正值!)
        "lpe0":    (8.0e-8, 1.5e-7),   # Nom: 1.01e-7 [cite: 775]
        "lpeb":    (0, 1.5e-6),
        "cdsc":    (0.1e-4, 2.1e-4),   # Nom: 1646.0 (注意你之前的800太低了)
        "lnfactor":  (0.01,0.1),

        #"prwg": (0,1),
        "lint": (-1e-8,8e-8),
        "lu0":   (0.001, 0.1),
        "lua":   (-1e-8,1e-8),
        "lub":   (-8e-18,3e-17),
        "luc":  (-1e-9,-3e-11),

        "dsub":     (0.1,0.8),
        "eta0":     (0.01,0.1),
        "etab" :    (-0.01,-0.05),




        # Vsat 随 L 衰减 [cite: 778] "lvsat = 3.57681E-3"
        "vsat":    (8e4, 6e5),     # Nom: 6.578e4 (这是关键!)
        #"lvsat":   (1e-3, 10e-3),
        "lags":    (1.0e-7, 8.0e-7),
        "la0":     (-2.0e-6,-5.0e-7) ,# Nom: 0.160
        "drout":   (0.02, 0.8),         # Nom: 0.56
        "rdsw": (0, 400.0),  # Nom: 1646.0 (注意你之前的800
        "pdiblc1": (0.01, 0.4),         # Nom: 0.28
        "pclm": (0.001,0.12),  # Nom: 1646.0 (注意你之前的800
    },
}


# 🚀 [新增] 告诉算法，哪些参数需要用“对数空间”去探索？
# 把那些跨越了 3 个数量级以上，或者你觉得需要极高精度的参数名字写进来
LOG_SCALE_PARAMS = ["rdsw"]  # 根据你的 device_setup 里的名字修改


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



