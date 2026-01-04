# test_gatekeeper.py
import torch
import numpy as np
from config.device_setup import PARAM_NAMES
from data.data_manager import DataManager
from spice.spice_driver import SpiceDriver
from optimizer.gatekeeper import Gatekeeper


def test_gatekeeper():
    print(">>> 🧪 开始测试 Gatekeeper (三层过滤)...")

    # 1. 准备环境
    dm = DataManager()
    # 注意：这里我们假设 meas_loader 已经能加载数据，否则 driver 会报错
    # 如果数据没准备好，driver 会返回惩罚值，但这不影响测试 Gatekeeper 的逻辑
    dm.load_all_data()

    driver = SpiceDriver(dm)
    gk = Gatekeeper(driver)

    # 构造一个测试用的参数向量 (Tensor)
    # 假设全是 0.5，符合物理范围
    valid_params = torch.tensor([0.5] * len(PARAM_NAMES), dtype=torch.double)

    # 构造一个 违规 的参数向量 (Vth < 0)
    # 找到 vth0 在列表中的索引
    vth_idx = [i for i, n in enumerate(PARAM_NAMES) if 'vth0' in n][0]
    bad_params = valid_params.clone()
    bad_params[vth_idx] = -1.0  # 制造硬约束违规

    # ==========================================
    # 测试 1: 硬约束拦截
    # ==========================================
    print("\n[Test 1] 硬约束拦截测试...")
    passed, penalty = gk.screen(bad_params, gp_model=None)
    if not passed and penalty >= 1e5:
        print("✅ 硬约束拦截成功！")
    else:
        print(f"❌ 硬约束失效！Passed={passed}, Penalty={penalty}")

    # ==========================================
    # 测试 2: 软约束 (调用 SPICE)
    # ==========================================
    print("\n[Test 2] 软约束 & SPICE 调用测试 (Low-Fi)...")
    # 这会真的去调 HSpice 跑一次长沟道，可能会花几秒钟
    try:
        passed, penalty = gk.screen(valid_params, gp_model=None)
        print(f"✅ SPICE 调用成功。结果: Passed={passed}, Penalty={penalty:.4f}")
        # 如果参数是随便填的(0.5)，物理上大概率是不通的，所以 passed=False 是正常的
        # 关键看有没有报错
    except Exception as e:
        print(f"❌ SPICE 调用或软约束计算崩溃: {e}")

    # ==========================================
    # 测试 3: 不确定性救援 (Mock GP)
    # ==========================================
    print("\n[Test 3] 不确定性救援测试...")

    # 模拟一个“假”的 GP 后验对象
    class MockPosterior:
        def __init__(self, sigma):
            self.variance = torch.tensor([sigma ** 2])  # 方差

    # 模拟一个“假”的 GP 模型
    class MockGP:
        def posterior(self, X):
            return MockPosterior(sigma=1.0)  # 设置很大的不确定性 (Sigma=1.0)

    # 即使参数很烂 (bad_params)，但如果 GP 此时很困惑 (Sigma大)，也应该放行
    # 注意：Gatekeeper 先查硬约束，如果硬约束挂了是直接拒的。
    # 为了测救援，我们需要一个“硬约束通过，但软约束不通过”的参数。
    # 这里我们简单复用 valid_params (它很可能软约束不通过)
    passed, penalty = gk.screen(valid_params, gp_model=MockGP())

    if passed:
        print("✅ 主动救援机制生效！(尽管物理可能不好，但因为不确定性高而放行)")
    else:
        print("⚠️ 救援未触发 (可能是 Sigma 阈值设置过高，或参数其实是好的)")


if __name__ == "__main__":
    test_gatekeeper()