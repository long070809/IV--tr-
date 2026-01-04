
import torch
from config.constraints import PhysicalConstraints
from config.turbo_settings import GATEKEEPER_UNCERTAINTY_TH, SOFT_CONSTRAINT_PENALTY

class Gatekeeper:
    def __init__(self, spice_driver):
        self.driver = spice_driver

    def screen(self, candidate_vec, gp_model=None):
        """
        三层筛选机制
        返回: (bool passed, float penalty)
        """
        # 1. [Hard] 符号约束 (无需仿真)
        p_dict = self.driver._vector_to_dict(candidate_vec)
        if not PhysicalConstraints.check_hard_constraints(p_dict):
            return False, 1e6 # 硬拦截

        # 2. [Low-Fi] 长沟道仿真 (软约束)
        # 运行 'low' 模式，只获取 loss 和 features
        result = self.driver.run_multidelity(candidate_vec, fidelity='low')
        soft_violation = PhysicalConstraints.calculate_soft_violation(result['features'])

        # 此时如果 violation <= 0，说明它是合格的物理参数，放行
        if soft_violation <= 0:
            return True, 0.0

        # 3. [Active Learning] 不确定性救援
        # 如果是初期(无模型)或不确定性极大，即使软约束失败也放行
        if gp_model is not None:
            with torch.no_grad():
                posterior = gp_model.posterior(candidate_vec.unsqueeze(0))
                sigma = posterior.variance.sqrt().item()

            if sigma > GATEKEEPER_UNCERTAINTY_TH:
                print(f"⚠️ [Rescue] 放行高不确定性样本 (Sigma={sigma:.2f})")
                return True, 0.0 # 放行以获取知识

        # 确信违规 -> 惩罚
        penalty = SOFT_CONSTRAINT_PENALTY + soft_violation * 10.0 + result['loss']
        return False, penalty
