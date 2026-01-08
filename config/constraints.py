
import numpy as np
from .device_setup import DEVICE_TYPE

#引用文章16，做了一个类，防止vth出现问题以及软约束防止跨导出问题
class PhysicalConstraints:
    @staticmethod
    def check_hard_constraints(params_dict):
        """
        [Layer 1] 硬约束: 违反直接判死刑 (Simulation-Free)
        """
        # 1. 符号与物理极限检查
        if DEVICE_TYPE == 'nmos':
            if params_dict.get('vth0', 0.5) < 0: return False
        else: # pmos
            if params_dict.get('vth0', -0.5) > 0: return False

        if params_dict.get('tox', 1e-9) <= 0: return False
        if params_dict.get('u0', 100) <= 0: return False
        if params_dict.get('vsat', 0) > 3e7: return False # 硅极限

        # 2. 几何逻辑检查 (示例: 长沟道 Vth 通常小于短沟道 - 无反短沟道时)
        # if params_dict.get('dvt0', 0) < 0: return False 

        return True

    @staticmethod
    def calculate_soft_violation(low_fi_features):
        """
        [Layer 2] 软约束: 基于长沟道仿真特征计算
        返回 > 0 的值表示违规程度
        """
        violation = 0.0

        # 1. 亚阈值斜率 SS 检查 (物理极限 ~60mV/dec)
        ss_val = low_fi_features.get('SS', 70)
        if ss_val < 59.5:
            violation += (60.0 - ss_val) * 10.0

        # 2. 跨导震荡检查 (min_gm 不应为负)
        min_gm = low_fi_features.get('min_gm', 0)
        if min_gm < -1e-9:
            violation += abs(min_gm) * 1e6

        return violation
