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