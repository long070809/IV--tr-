import os
os.environ["OMP_NUM_THREADS"] = "1" # <--- 必须放在最最前面！
import sys
import torch
import numpy as np
import re
from pathlib import Path

# 导入
from config.turbo_settings import *
from config.device_setup import PARAM_NAMES, PARAM_BOUNDS_DICT
from data.data_manager import DataManager
from spice.spice_driver import SpiceDriver
from optimizer.turbo_agent import TurboAgent


def denormalize_params(normalized_tensor):
    """反归一化工具"""
    lower_bounds = []
    upper_bounds = []
    for name in PARAM_NAMES:
        if name in PARAM_BOUNDS_DICT:
            lb, ub = PARAM_BOUNDS_DICT[name]
        else:
            lb, ub = 0.0, 1.0
        lower_bounds.append(lb)
        upper_bounds.append(ub)
    lbs = np.array(lower_bounds)
    ubs = np.array(upper_bounds)

    if torch.is_tensor(normalized_tensor):
        vals = normalized_tensor.detach().cpu().numpy().flatten()
    else:
        vals = np.array(normalized_tensor).flatten()

    physical_vals = lbs + vals * (ubs - lbs)
    return dict(zip(PARAM_NAMES, physical_vals))


def main():
    print("==================================================")
    print("   TuRBO-m + SPSA-Guided Staged Optimization")
    print("==================================================")

    # 1. 准备数据和驱动
    dm = DataManager()
    dm.load_all_data()

    driver = SpiceDriver(dm)
    agent = TurboAgent(driver)

    # 2. 初始化 (Stage 1 LHS)
    # 这会运行 N_INIT 次仿真，建立初始 CV 模型
    agent.init_samples()

    # 3. 优化主循环
    print("\n>>> Starting Optimization Loop...")

    # [修改点] 不再手动计数，直接以真实数据量为准
    # 也不再手动调用 SDR，全部交给 TurboAgent 内部处理
    while len(agent.train_Y) < MAX_EVALS:
        try:
            # Agent 内部会自动处理：
            # 1. 判断是否切 Stage
            # 2. 如果切 Stage，自动跑 SPSA 预热
            # 3. 跑 TuRBO 迭代
            agent.step()

        except KeyboardInterrupt:
            print("\n⚠️ User interrupted.")
            break
        except Exception as e:
            # 打印完整的错误堆栈，方便调试
            import traceback
            traceback.print_exc()
            print(f"\n❌ Error: {e}")
            break

    # 4. 保存最佳结果
    print("\n===========================================")
    print("🏆 Optimization Finished!")
    print("===========================================")

    if len(agent.train_Y) == 0: return

    # 找到历史最佳点 (注意 train_Y 存的是负 Loss，越大越好)
    best_idx = agent.train_Y.argmax().item()
    best_loss = -agent.train_Y[best_idx].item()
    raw_best_tensor = agent.train_X[best_idx]

    print(f"🌟 Final Best Loss: {best_loss:.6e}")
    print(f"🌟 Total Evals: {len(agent.train_Y)}")

    # 反归一化
    best_params_dict = denormalize_params(raw_best_tensor)

    # 打印前10个重要参数
    print("\n📝 Best Parameters (Top 10 preview):")
    count = 0
    for k, v in best_params_dict.items():
        if count < 10: print(f"  {k:<10}: {v:.6g}")
        count += 1
    if count >= 10: print("  ...")

    # 5. 生成最终 Model Card (.l 文件)
    if not Path(MODEL_CARD_PATH).exists():
        print(f"❌ Error: Model template not found at {MODEL_CARD_PATH}")
        return

    raw_model_content = Path(MODEL_CARD_PATH).read_text(encoding='utf-8', errors='ignore')
    final_content = raw_model_content

    # 正则替换参数值
    for key, val in best_params_dict.items():
        # 匹配 key = val 或 key=val，不区分大小写
        pattern = re.compile(fr"(\b{key}\b\s*=\s*)(['\"]?[\d\.\+\-eE]+['\"]?)", re.IGNORECASE)
        if pattern.search(final_content):
            final_content = pattern.sub(fr"\g<1>{val:.6g}", final_content)

    # 保存文件
    output_path = Path("final_best_model.l")
    output_path.write_text(final_content, encoding='utf-8')
    print(f"\n✅ Final Model Saved: {output_path.resolve()}")


if __name__ == "__main__":
    main()