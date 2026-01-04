
import sys
from config.turbo_settings import *
from data.data_manager import DataManager
from spice.spice_driver import SpiceDriver
from optimizer.turbo_agent import TurboAgent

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
    for i in range(MAX_EVALS // BATCH_SIZE):
        print(f"\n--- Iteration {i+1} ---")
        agent.step()

    #6保存最佳历史
    print("\n===========================================")
    print("🏆 优化结束！正在导出最佳模型...")
    print("===========================================")

    # 1. 找到历史最佳点
    # train_Y 是负的 Loss (因为 BoTorch 是最大化)，所以找 max()
    best_idx = agent.train_Y.argmax().item()
    best_loss = -agent.train_Y[best_idx].item()
    best_params_tensor = agent.train_X[best_idx]

    print(f"🌟 Best Loss: {best_loss:.6e}")
    print(f"📍 Best Params Index: {best_idx}")

    # 2. 将 Tensor 转回字典
    # 借用 driver 里的工具函数，或者手动转
    from config.device_setup import PARAM_NAMES
    best_params_dict = dict(zip(PARAM_NAMES, best_params_tensor.cpu().numpy().flatten()))

    print("\n📝 最佳参数列表:")
    for k, v in best_params_dict.items():
        print(f"  {k:<10}: {v:.6g}")

    # 3. 读取原始模型模板
    from pathlib import Path
    from config.turbo_settings import MODEL_CARD_PATH
    import re

    raw_model_content = Path(MODEL_CARD_PATH).read_text(encoding='utf-8', errors='ignore')

    # 4. 执行参数替换 (Patch)
    # 这里直接复用 spice_runner 里的逻辑，或者为了独立性重写一遍简单的
    final_content = raw_model_content

    # A. 替换参数
    for key, val in best_params_dict.items():
        # 正则替换 key=val (注意缩进：这里有 4 个空格)
        pattern = re.compile(fr"(\b{key}\b\s*=\s*)(['\"]?[\d\.\+\-eE]+['\"]?)", re.IGNORECASE)
        if pattern.search(final_content):
            final_content = pattern.sub(fr"\g<1>{val:.6g}", final_content)

    # B. 别忘了那个关键的 capmod 补丁！
    if re.search(r"\bcapmod\s*=\s*0", final_content, re.IGNORECASE):
        final_content = re.sub(r"(\bcapmod\s*=\s*)0", r"\g<1>3", final_content, flags=re.IGNORECASE)

    # 5. 保存到文件
    output_path = Path("final_best_model.l")
    output_path.write_text(final_content, encoding='utf-8')

    print(f"\n✅ 最佳模型已保存至: {output_path.resolve()}")
    print("🚀 你可以直接用这个文件去 HSpice 跑验证了！")

if __name__ == "__main__":
    main()
