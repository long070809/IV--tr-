# -*- coding: utf-8 -*-
# data/meas_loader.py
import re
import pandas as pd
from pathlib import Path

def load_measurement_data(filepath):
    """
    [通用 Loader] 支持 I-V (.mea) 和 C-V (.mea)
    自动识别是电流数据 (ID) 还是电容数据 (CGG)。
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"❌ [Loader] 文件未找到: {filepath}")

    print(f"[Loader] 正在读取: {path.name}")

    data_list = []
    current_page_vars = {}
    current_curve_val = 0.0
    axis_map = {'x': None, 'y': None, 'p': None}

    # ==========================================
    # 1. 扩充关键字映射 (兼容 CV)
    # ==========================================
    key_std = {
        # 电压
        'vgs': 'VGS', 'vg': 'VGS', 'g': 'VGS',
        'vds': 'VDS', 'vd': 'VDS', 'd': 'VDS',
        'vbs': 'VBS', 'vb': 'VBS', 'b': 'VBS',
        # 电流 (IV)
        'ids': 'ID', 'id': 'ID',
        # 电容 (CV) - 新增
        'cgg': 'CGG', 'cgc': 'CGG', # 有些文件叫 cgc (gate-channel)
        'cgd': 'CGD', 'cgs': 'CGS',
        # 几何
        'w': 'W', 'l': 'L', 't': 'TEMP', 'nf': 'NF'
    }

    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        if not line or line.startswith('condition') or line.startswith('#'):
            continue

        # --- 解析 Page (坐标轴定义) ---
        if line.startswith('Page'):
            current_page_vars = {}
            axis_map = {'x': None, 'y': None, 'p': None}

            paren = re.search(r'\((.*?)\)', line)
            if paren:
                for item in paren.group(1).split(','):
                    if '=' in item:
                        k, v = item.split('=')
                        k, v = k.strip().lower(), v.strip().lower()
                        if k in axis_map and v in key_std:
                            axis_map[k] = key_std[v]

            # 提取固定变量 (W, L, NF...)
            brace = re.search(r'\{(.*?)\}', line)
            if brace:
                for item in brace.group(1).split(','):
                    if '=' in item:
                        k, v = item.split('=')
                        std_k = key_std.get(k.strip().lower())
                        if std_k:
                            try:
                                current_page_vars[std_k] = float(v)
                            except:
                                pass
            continue

        # --- 解析 Curve (步进) ---
        if line.startswith('curve'):
            val = re.search(r'\{\s*([-.0-9eE]+)\s*\}', line)
            if val:
                current_curve_val = float(val.group(1))
            continue

        # --- 解析 数据 ---
        parts = line.split()
        if len(parts) == 2:
            try:
                val1 = float(parts[0])
                val2 = float(parts[1])
                row = current_page_vars.copy()
                if axis_map['x']: row[axis_map['x']] = val1
                if axis_map['y']: row[axis_map['y']] = val2
                if axis_map['p']: row[axis_map['p']] = current_curve_val
                data_list.append(row)
            except ValueError:
                pass

    # ==========================================
    # 2. 数据清洗 (智能区分 IV / CV)
    # ==========================================
    if not data_list:
        print(f"    ⚠️ [Loader] 空文件: {path.name}")
        return pd.DataFrame()

    df = pd.DataFrame(data_list)

    # 基础电压列 (必须有，没有补0)
    base_cols = ['VGS', 'VDS', 'VBS']
    for col in base_cols:
        if col not in df.columns:
            df[col] = 0.0
        else:
            df[col] = df[col].fillna(0.0)

    # 判断数据类型
    # 如果有 CGG，说明是 C-V 数据
    if 'CGG' in df.columns:
        final_cols = base_cols + ['CGG']
        print(f"    ℹ️ [Type] 识别为 C-V 数据 (包含 CGG)")
    # 否则默认找 ID，说明是 I-V 数据
    elif 'ID' in df.columns:
        final_cols = base_cols + ['ID']
        print(f"    ℹ️ [Type] 识别为 I-V 数据 (包含 ID)")
    else:
        print(f"    ⚠️ [Loader] 未找到 ID 或 CGG 列，数据可能无效！")
        return df # 返回原始数据以便排查

    # 只保留有效列
    df = df[final_cols]

    # 去重
    before = len(df)
    df = df.drop_duplicates(subset=base_cols)
    print(f"    -> 加载完成: {len(df)} 点 (去重: {before - len(df)})")

    return df