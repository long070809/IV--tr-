import torch
from config.constraints import PhysicalConstraints
from config.turbo_settings import GATEKEEPER_UNCERTAINTY_TH, SOFT_CONSTRAINT_PENALTY, DEVICE


class Gatekeeper:
    def __init__(self, spice_driver):
        self.driver = spice_driver

    def screen(self, candidate_vec, gp_model=None, current_stage=1, active_indices=None):
        """
        三层筛选机制 (适配子空间 GP 和 分步策略)

        :param candidate_vec: 完整维度的参数 [80-dim]
        :param gp_model: 子空间训练的 GP 模型 [20-dim]
        :param current_stage: 当前优化阶段
        :param active_indices: GP 对应的参数索引列表 (用于切片)
        """
        # 1. [Hard] 符号/范围硬约束 (极快，必须做)
        # 这步不需要仿真，瞬间完成
        p_dict = self.driver._vector_to_dict(candidate_vec)
        if not PhysicalConstraints.check_hard_constraints(p_dict):
            return False, 1e6  # 硬拦截

        # 2. [Low-Fi] 物理软约束 (分阶段执行)
        # 只有在 Stage >= 2 (开始修 DC) 时，才去检查 SS/Gm 等 IV 特性
        # Stage 1 (CV) 时，IV 还没修，检查也没用，直接跳过
        soft_violation = 0.0
        features = {}

        if current_stage >= 2:
            # 运行 Low-Fi，显式指定跑 'long' 任务来提取特征
            # 注意：Driver 里的 run_multidelity 会返回 features
            result = self.driver.run_multidelity(
                candidate_vec,
                fidelity='low',
                active_tasks=['long']
            )

            features = result.get('features', {})
            # 计算违反程度 (比如 SS > 100 mV/dec)
            soft_violation = PhysicalConstraints.calculate_soft_violation(features)

            # 如果物理特性合格，直接放行
            if soft_violation <= 0:
                return True, 0.0

        # 3. [Active Learning] 不确定性救援 (维度适配版)
        # 只有当软约束失败 (soft_violation > 0) 时才进这里
        if gp_model is not None and active_indices is not None:
            # [关键修复] 对 candidate_vec 进行切片，以匹配 GP 的维度
            idx_tensor = torch.tensor(active_indices, dtype=torch.long, device=DEVICE)
            cand_sub = candidate_vec.index_select(0, idx_tensor).unsqueeze(0)  # [1, 20]

            with torch.no_grad():
                posterior = gp_model.posterior(cand_sub)
                sigma = posterior.variance.sqrt().item()

            if sigma > GATEKEEPER_UNCERTAINTY_TH:
                print(f"⚠️ [Rescue] 放行高不确定性样本 (Sigma={sigma:.2f})")
                return True, 0.0  # 放行以获取知识

        # 4. 最终判决
        # 如果是 Stage 1，soft_violation 默认为 0，直接通过
        if soft_violation <= 0:
            return True, 0.0

        # 确信违规 -> 惩罚
        # 这里的 result['loss'] 可能没定义(如果上面没跑仿真)，做个容错
        sim_loss = result.get('loss', 0.0) if 'result' in locals() else 0.0
        penalty = SOFT_CONSTRAINT_PENALTY + soft_violation * 10.0 + sim_loss
        return False, penalty