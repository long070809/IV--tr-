import sys
import torch
import numpy as np
import re
from pathlib import Path

# 导入你的模块
from config.turbo_settings import *
from config.device_setup import PARAM_NAMES, PARAM_BOUNDS_DICT  # <--- 必须导入这个字典！
from data.data_manager import DataManager
from spice.spice_driver import SpiceDriver
from optimizer.turbo_agent import TurboAgent


def denormalize_params(normalized_tensor):
    """
    [关键修复] 将 TuRBO 的 [0, 1] 数值还原为物理真实值
    """
    # 1. 从配置中获取边界
    # 必须确保顺序与 PARAM_NAMES 一致
    lower_bounds = []
    upper_bounds = []

    for name in PARAM_NAMES:
        if name in PARAM_BOUNDS_DICT:
            lb, ub = PARAM_BOUNDS_DICT[name]
        else:
            # 兜底逻辑（正常配置下不应该走到这里）
            lb, ub = 0.0, 1.0
        lower_bounds.append(lb)
        upper_bounds.append(ub)

    lbs = np.array(lower_bounds)
    ubs = np.array(upper_bounds)

    # 2. 转为 Numpy
    if torch.is_tensor(normalized_tensor):
        vals = normalized_tensor.detach().cpu().numpy().flatten()
    else:
        vals = np.array(normalized_tensor).flatten()

    # 3. 应用公式: Physical = Lower + Normalized * (Upper - Lower)
    physical_vals = lbs + vals * (ubs - lbs)

    return dict(zip(PARAM_NAMES, physical_vals))


def main():
    print("==================================================")
    print("   TuRBO-m + Multi-Fidelity BSIM Extraction")
    print("==================================================")

    # 1. 加载数据
    dm = DataManager()
    dm.load_all_data()

    # 2. 准备仿真驱动
    driver = SpiceDriver(dm)

    # 3. 准备智能体
    agent = TurboAgent(driver)

    # 4. 初始化 (LHS)
    agent.init_samples()

    # 5. 主循环
    print("\n>>> Starting TuRBO Optimization Loop...")

    # 加个安全检查，防止 MAX_EVALS 小于 BATCH_SIZE 报错
    n_batches = max(1, MAX_EVALS // BATCH_SIZE)

    for i in range(n_batches):
        print(f"\n--- Iteration {i + 1} / {n_batches} ---")
        try:
            agent.step()
        except KeyboardInterrupt:
            print("\n⚠️ 用户中断优化，正在保存当前最佳结果...")
            break
        except Exception as e:
            print(f"\n❌ 优化过程出错: {e}")
            break

    # 6. 保存最佳历史
    print("\n===========================================")
    print("🏆 优化结束！正在导出最佳模型...")
    print("===========================================")

    # 1. 找到历史最佳点
    if len(agent.train_Y) == 0:
        print("❌ 未收集到数据。")
        return

    # train_Y 是负的 Loss (因为 BoTorch 是最大化)，所以找 max
    best_idx = agent.train_Y.argmax().item()
    best_loss = -agent.train_Y[best_idx].item()

    # [注意] 这里拿到的是原始归一化参数 [0, 1]
    raw_best_tensor = agent.train_X[best_idx]

    print(f"🌟 Best Loss: {best_loss:.6e}")
    print(f"📍 Best Params Index: {best_idx}")

    # 2. [修复] 反归一化为物理数值
    # 千万不能直接用 raw_best_tensor！
    best_params_dict = denormalize_params(raw_best_tensor)

    print("\n📝 最佳物理参数列表 (前10个):")
    count = 0
    for k, v in best_params_dict.items():
        if count < 10:
            print(f"  {k:<10}: {v:.6g}")
        count += 1
    if count >= 10: print("  ... (其余省略)")

    # 3. 读取模板
    raw_model_content = Path(MODEL_CARD_PATH).read_text(encoding='utf-8', errors='ignore')

    # 4. 执行替换 (Patch)
    final_content = raw_model_content

    # A. 替换参数
    for key, val in best_params_dict.items():
        # 正则替换 "key = value" 或 "key=value"
        # 使用 \b 确保全字匹配，避免把 vth0 替换到 dvth0 里
        pattern = re.compile(fr"(\b{key}\b\s*=\s*)(['\"]?[\d\.\+\-eE]+['\"]?)", re.IGNORECASE)
        if pattern.search(final_content):
            final_content = pattern.sub(fr"\g<1>{val:.6g}", final_content)

    # B. 针对 capmod 的特殊补丁 (如果需要)
    # 通常 BSIM4 做 CV 拟合需要 capmod=2 或 3
    if re.search(r"\bcapmod\s*=\s*0", final_content, re.IGNORECASE):
        # 如果你的模板默认是 0，这里可以强行改为 2 或 3
        # final_content = re.sub(r"(\bcapmod\s*=\s*)0", r"\g<1>3", final_content, flags=re.IGNORECASE)
        pass

        # 5. 保存
    output_path = Path("final_best_model.l")
    output_path.write_text(final_content, encoding='utf-8')

    print(f"\n✅ 最佳模型已保存至: {output_path.resolve()}")
    print("🚀 你现在可以用这个 .l 文件去 HSpice 跑验证了！")


if __name__ == "__main__":
    main()