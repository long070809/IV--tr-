# -*- coding: utf-8 -*-
"""
[Debug Tool V3] 数据对齐与可视化校验工具 (综合版)
功能：
1. 严格检查点数对齐 (Coverage)。
2. 绘制 Sim vs Meas 对比图，直观展示数量级差异。
3. 打印最大值对比，辅助判断是否需要调整 NF/W。
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 设置绘图风格
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')


def check_and_plot(sim_path, meas_path, task_name="Unknown"):
    print(f"\n{'=' * 80}")
    print(f"🕵️‍♂️ 正在诊断任务: [ {task_name} ]")
    print(f"{'=' * 80}")

    # 1. 检查文件
    if not os.path.exists(sim_path):
        print(f"❌ 仿真文件缺失: {sim_path}")
        return
    if not os.path.exists(meas_path):
        print(f"❌ 测量文件缺失: {meas_path}")
        return

    # 2. 读取数据
    try:
        df_sim = pd.read_csv(sim_path)
        df_meas = pd.read_csv(meas_path)
    except Exception as e:
        print(f"❌ 读取 CSV 失败: {e}")
        return

    # 3. 统一列名
    rename_map = {
        'Ids': 'ID', 'Ids_meas': 'ID', 'id': 'ID',
        'Cgg': 'CGG', 'cgg': 'CGG',
        'Vgs': 'VGS', 'vgs': 'VGS',
        'Vds': 'VDS', 'vds': 'VDS',
        'Vbs': 'VBS', 'vbs': 'VBS',
        'v_scan_p': 'VBS'
    }
    df_meas.rename(columns=rename_map, inplace=True)
    df_sim.rename(columns=rename_map, inplace=True)  # 仿真数据也防一手

    # 4. 模式识别
    is_cv = 'CV' in task_name or 'cv' in task_name.lower() or 'CGG' in df_meas.columns
    target_col = 'CGG' if is_cv else 'ID'

    # 5. 关键偏置列检查 & 补全
    bias_cols = ['VGS', 'VDS', 'VBS']
    for c in bias_cols:
        if c not in df_sim.columns: df_sim[c] = 0.0
        if c not in df_meas.columns: df_meas[c] = 0.0
        # 取整
        df_sim[c] = df_sim[c].round(3)
        df_meas[c] = df_meas[c].round(3)

    # =========================================================
    # Part A: 数值与数量级检查
    # =========================================================
    if target_col not in df_sim.columns or target_col not in df_meas.columns:
        print(f"❌ 缺少关键数据列 {target_col}，无法对比。")
        return

    # 峰值对比
    max_sim = df_sim[target_col].abs().max()
    max_meas = df_meas[target_col].abs().max()

    print(f"\n📏 数量级检查 ({target_col}):")
    print(f"   Meas Max: {max_meas:.4e}")
    print(f"   Sim  Max: {max_sim:.4e}")

    if max_meas > 0:
        ratio = max_sim / max_meas
        print(f"   👉 比例 (Sim/Meas): {ratio:.4f} x")

        if ratio < 0.1 or ratio > 10.0:
            print(f"   ⚠️ [严重警告] 数量级差异巨大！请检查 Finger 数 (NF) 或 宽度 (W)。")
            if ratio < 0.1:
                print(f"      -> 建议 NF 增大 {1 / ratio:.1f} 倍")
            else:
                print(f"      -> 建议 NF 减小 {ratio:.1f} 倍")
        elif 0.8 < ratio < 1.2:
            print(f"   ✅ 数量级匹配良好。")
        else:
            print(f"   ⚠️ 存在一定偏差，可能是参数 (Vth/Tox) 问题。")
    else:
        print(f"   ⚠️ 测量数据全为 0？")

    # =========================================================
    # Part B: 点数对齐检查
    # =========================================================
    df_sim['FP'] = df_sim.apply(lambda x: f"{x['VGS']:.3f}_{x['VDS']:.3f}_{x['VBS']:.3f}", axis=1)
    df_meas['FP'] = df_meas.apply(lambda x: f"{x['VGS']:.3f}_{x['VDS']:.3f}_{x['VBS']:.3f}", axis=1)

    set_sim = set(df_sim['FP'])
    set_meas = set(df_meas['FP'])
    common = set_sim.intersection(set_meas)

    print(f"\n📊 点数对齐:")
    print(f"   Meas: {len(set_meas)}, Sim: {len(set_sim)}, Aligned: {len(common)}")
    if len(common) < len(set_meas):
        print(f"   ❌ 覆盖率不足: {len(common) / len(set_meas) * 100:.1f}% (部分偏置点漏跑)")
    else:
        print(f"   ✅ 覆盖率 100%")

    # =========================================================
    # Part C: 可视化绘图
    # =========================================================
    print(f"\n🎨 正在绘图...")

    # 筛选对齐的数据进行画图 (避免画出无关的点)
    # 使用 Inner Join
    merged = pd.merge(df_meas, df_sim, on=bias_cols, suffixes=('_m', '_s'), how='inner')

    if merged.empty:
        print("❌ 无法画图：没有对齐的数据点！")
        return

    plt.figure(figsize=(12, 5))

    # --- CV 模式绘图 ---
    if is_cv:
        plt.subplot(1, 1, 1)
        plt.title(f"{task_name} - Cgg vs Vgs\nSim/Meas Ratio: {ratio:.2f}x")

        # 往往 CV 是扫 Vgs，Vds/Vbs 固定
        # 这里直接画所有点，如果线条乱，说明有多个偏置
        plt.plot(merged['VGS'], merged[f'{target_col}_m'], 'k-', linewidth=2, label='Meas')
        plt.plot(merged['VGS'], merged[f'{target_col}_s'], 'r--', linewidth=2, label='Sim')

        plt.xlabel('VGS (V)')
        plt.ylabel('Cgg (F)')
        plt.legend()
        plt.grid(True, alpha=0.3)

    # --- IV 模式绘图 ---
    else:
        # 子图 1: Id-Vg (Log Scale)
        plt.subplot(1, 2, 1)
        plt.title(f"{task_name} - Id-Vg (Log)\nCheck Subthreshold & Vth")

        # 筛选 Vbs=0, Vds=0.05 (Linear) 和 Vds=High (Sat)
        # 这里做个简单的去重绘图，防止几千条线堆在一起
        unique_vds = sorted(merged['VDS'].unique())
        draw_vds = [unique_vds[0], unique_vds[-1]] if len(unique_vds) > 1 else unique_vds

        for vds in draw_vds:
            # 筛选数据
            sub = merged[(merged['VDS'] == vds) & (merged['VBS'] == 0)]
            if len(sub) > 0:
                sub = sub.sort_values('VGS')
                plt.semilogy(sub['VGS'], sub[f'ID_m'].abs(), '-', label=f'Meas Vd={vds}')
                plt.semilogy(sub['VGS'], sub[f'ID_s'].abs(), '--', label=f'Sim Vd={vds}')

        plt.xlabel('VGS (V)')
        plt.ylabel('ID (A)')
        plt.legend()
        plt.grid(True, which='both', alpha=0.3)

        # 子图 2: Id-Vd (Linear Scale)
        plt.subplot(1, 2, 2)
        plt.title(f"{task_name} - Id-Vd (Linear)\nCheck Drive Current & Saturation")

        # 筛选几个 VGS 画输出曲线
        unique_vgs = sorted(merged['VGS'].unique())
        # 抽 4 条线
        step = max(1, len(unique_vgs) // 4)
        draw_vgs = unique_vgs[::step]

        for vgs in draw_vgs:
            sub = merged[(merged['VGS'] == vgs) & (merged['VBS'] == 0)]
            if len(sub) > 0:
                sub = sub.sort_values('VDS')
                plt.plot(sub['VDS'], sub[f'ID_m'], '-', label=f'Meas Vg={vgs}')
                plt.plot(sub['VDS'], sub[f'ID_s'], '--', label=f'Sim Vg={vgs}')

        plt.xlabel('VDS (V)')
        plt.ylabel('ID (A)')
        # plt.legend() # 图例太多可能会遮挡
        plt.grid(True, alpha=0.3)

    plt.tight_layout()
    save_name = f"check_visual_{task_name}.png"
    plt.savefig(save_name)
    print(f"📸 对比图已保存: {save_name}")
    # plt.show() # 如果是在服务器运行，注释掉这行


# =========================================================
# 脚本入口
# =========================================================
if __name__ == "__main__":
    # 路径配置
    base_dir = Path(os.getcwd())
    debug_dir = base_dir / "debug_hspice"
    check_dir = base_dir / "data" / "debug_check"

    # 1. 检查 Long Channel
    if os.path.exists(debug_dir / "debug_long.csv"):
        check_and_plot(
            debug_dir / "debug_long.csv",
            check_dir / "check_long.csv",
            "Long_Channel_IV"
        )
    else:
        print("⚠️ 还没有 debug_long.csv，请先运行主程序跑一轮仿真。")

    # 2. 检查 CV Macro
    if os.path.exists(debug_dir / "debug_cv_macro.csv"):
        check_and_plot(
            debug_dir / "debug_cv_macro.csv",
            check_dir / "check_cv_macro.csv",
            "CV_Macro"
        )