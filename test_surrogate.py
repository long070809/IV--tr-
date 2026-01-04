# test_surrogate.py
import torch
from config.turbo_settings import PARAM_DIM, DEVICE, DTYPE
from optimizer.surrogate import create_gp_model


def test_gp():
    print(">>> 🧪 开始测试高斯过程 (GP) 模型...")

    # 1. 制造假数据
    # 假设有 10 个样本，每个样本 30 维
    n_samples = 10
    train_X = torch.rand(n_samples, PARAM_DIM, dtype=DTYPE, device=DEVICE)
    # 假设目标值 (Loss) 在 0~10 之间，注意 BoTorch 通常需要 Y 是 (n, 1) 形状
    train_Y = torch.rand(n_samples, 1, dtype=DTYPE, device=DEVICE) * 10.0

    print(f"    生成假数据: X={train_X.shape}, Y={train_Y.shape}")

    # 2. 尝试构建并训练模型
    print("\n[Test] 构建 GP 模型 (带 Input Warping)...")
    try:
        # 这里调用你写的 create_gp_model
        model = create_gp_model(train_X, train_Y, use_warping=True)
        print("✅ 模型构建与训练成功！")

        # 3. 简单预测
        test_x = torch.rand(1, PARAM_DIM, dtype=DTYPE, device=DEVICE)
        posterior = model.posterior(test_x)
        mean = posterior.mean.item()
        sigma = posterior.variance.sqrt().item()
        print(f"✅ 预测测试通过: Mean={mean:.4f}, Sigma={sigma:.4f}")

    except Exception as e:
        print(f"❌ GP 模型崩溃: {e}")
        print("    建议检查: 数据类型是否统一 (Double/Float)? 是否安装了 GPyTorch?")


if __name__ == "__main__":
    test_gp()