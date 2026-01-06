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


def calculate_sdr_bounds(agent, top_k=10, expansion=0.1): #agent是一个对象，相当于里面的审计员都在这
    """
    [SDR 核心算法]
    根据历史最好的 K 个点，计算新的缩减边界。
    参数都是归一化的 [0,1]。
    expansion: 扩充系数 (论文里的 alpha/gamma)，防止缩太死。
    """
    if len(agent.train_Y) < top_k:
        return None, None

    # 1. 找到最好的 Top-K 个点的索引
    # train_Y 是负 Loss (越大越好)
    top_indices = torch.topk(agent.train_Y.flatten(), k=top_k).indices

    # 2. 取出对应的 X (归一化参数)
    top_X = agent.train_X[top_indices]  # shape: (k, dim)

    # 3. 计算每一维的 Min 和 Max
    min_vals = top_X.min(dim=0).values
    max_vals = top_X.max(dim=0).values

    # 4. 计算当前跨度
    widths = max_vals - min_vals

    # 5. 向外扩充 (SDR 论文逻辑)
    # 新下限 = Min - 0.1 * Width
    # 新上限 = Max + 0.1 * Width
    new_lb = min_vals - expansion * widths
    new_ub = max_vals + expansion * widths

    # 6. 钳位到 [0, 1] (不能超出物理定义的绝对边界)
    new_lb = torch.clamp(new_lb, 0.0, 1.0)
    new_ub = torch.clamp(new_ub, 0.0, 1.0)

    return new_lb, new_ub


def main():
    print("==================================================")
    print("   TuRBO-m + SDR + Anisotropic Warping")
    print("==================================================")

    dm = DataManager()
    dm.load_all_data()

    driver = SpiceDriver(dm)
    agent = TurboAgent(driver)





    # 4. 初始化 (LHS)
    agent.init_samples()

    # 5. 优化主循环 (带 SDR 调度)
    print("\n>>> Starting Optimization Loop...")

    n_total_evals = MAX_EVALS
    current_evals = N_INIT
    iteration = 0

    # SDR 调度参数
    SDR_INTERVAL = 5  # 每 40 轮 (Batch) 触发一次 SDR
    # =========================================================
    # 🕵️‍♂️ [手动探针] 物理地形侦察
    # =========================================================
    print("\n🔍 [Debug Probe] 正在手动扫描 UA 的物理地形...")



    while current_evals < n_total_evals:
        iteration += 1
        print(f"\n--- Iteration {iteration} (Evals: {current_evals}) ---")

        # [SDR 触发逻辑]
        if iteration > 0 and iteration % SDR_INTERVAL == 0:
            print(f"\n📉 [SDR Triggered] 正在分析 Top-10 样本以缩减搜索空间...")
            new_lb, new_ub = calculate_sdr_bounds(agent, top_k=15, expansion=0.1)
            if new_lb is not None:
                agent.set_sdr_bounds(new_lb, new_ub)

                # 打印一下 Vth0 (假设是第0个) 的新范围看看
                print(f"    Debug: Vth0 New Range (Norm): [{new_lb[0]:.3f}, {new_ub[0]:.3f}]")

        try:
            agent.step()
            current_evals += BATCH_SIZE  # 近似计数
        except KeyboardInterrupt:
            print("\n⚠️ User interrupted.")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            break

    # 6. 保存最佳结果
    print("\n===========================================")
    print("🏆 Optimization Finished!")
    print("===========================================")

    if len(agent.train_Y) == 0: return

    best_idx = agent.train_Y.argmax().item()
    best_loss = -agent.train_Y[best_idx].item()
    raw_best_tensor = agent.train_X[best_idx]

    print(f"🌟 Best Loss: {best_loss:.6e}")

    # 反归一化并保存
    best_params_dict = denormalize_params(raw_best_tensor)

    print("\n📝 Best Parameters:")
    count = 0
    for k, v in best_params_dict.items():
        if count < 10: print(f"  {k:<10}: {v:.6g}")
        count += 1
    if count >= 10: print("  ...")

    # 读取并替换模型
    raw_model_content = Path(MODEL_CARD_PATH).read_text(encoding='utf-8', errors='ignore')
    final_content = raw_model_content

    for key, val in best_params_dict.items():
        pattern = re.compile(fr"(\b{key}\b\s*=\s*)(['\"]?[\d\.\+\-eE]+['\"]?)", re.IGNORECASE)
        if pattern.search(final_content):
            final_content = pattern.sub(fr"\g<1>{val:.6g}", final_content)

    if re.search(r"\bcapmod\s*=\s*0", final_content, re.IGNORECASE):
        pass

    output_path = Path("final_best_model.l")
    output_path.write_text(final_content, encoding='utf-8')
    print(f"\n✅ Model Saved: {output_path.resolve()}")
    # 调试代码
    if key == "toxe":
        if pattern.search(final_content):
            print(f"✅ 成功找到并替换了 toxe -> {val}")
        else:
            print(f"❌ 警告：在文件中没找到 toxe！请检查拼写或正则。")

if __name__ == "__main__":
    main()