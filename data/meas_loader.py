# -*- coding: utf-8 -*-#完成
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

    key_std = {
        # 电压
        'vgs': 'VGS', 'vg': 'VGS', 'g': 'VGS',
        'vds': 'VDS', 'vd': 'VDS', 'd': 'VDS',
        'vbs': 'VBS', 'vb': 'VBS', 'b': 'VBS',
        # 电流 (IV)
        'ids': 'ID', 'id': 'ID',
        # 电容 (CV)
        'cgg': 'CGG', 'cgc': 'CGG',
        'cgd': 'CGD', 'cgs': 'CGS',
        # 几何
        'w': 'W', 'l': 'L', 't': 'TEMP', 'nf': 'NF'
    }

    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        if not line or line.lower().startswith('condition') or line.startswith('#'):
            continue

        # --- 解析 Page (坐标轴定义) ---
        if line.lower().startswith('page'):
            current_page_vars = {}
            axis_map = {'x': None, 'y': None, 'p': None}

            paren = re.search(r'\((.*?)\)', line)
            if paren:
                for item in paren.group(1).split(','):
                    if '=' in item:
                        k, v = item.split('=', 1)
                        k = k.strip().lower()
                        v = v.strip().lower()
                        if k in axis_map and v in key_std:
                            axis_map[k] = key_std[v]

            brace = re.search(r'\{(.*?)\}', line)
            if brace:
                for item in brace.group(1).split(','):
                    if '=' in item:
                        k, v = item.split('=', 1)
                        std_k = key_std.get(k.strip().lower())
                        if std_k:
                            try:
                                current_page_vars[std_k] = float(v)
                            except:
                                pass
            continue

        # --- 解析 Curve (步进) ---
        if line.lower().startswith('curve'):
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
                if axis_map['x']:
                    row[axis_map['x']] = val1
                if axis_map['y']:
                    row[axis_map['y']] = val2
                if axis_map['p']:
                    row[axis_map['p']] = current_curve_val
                data_list.append(row)
            except ValueError:
                pass

    if not data_list:
        print(f"    ⚠️ [Loader] 空文件: {path.name}")
        return pd.DataFrame()

    df = pd.DataFrame(data_list)

    base_cols = ['VGS', 'VDS', 'VBS']
    for col in base_cols:
        if col not in df.columns:
            df[col] = 0.0
        else:
            df[col] = df[col].fillna(0.0)

    if 'CGG' in df.columns:
        final_cols = base_cols + ['CGG']
        print(f"    ℹ️ [Type] 识别为 C-V 数据 (包含 CGG)")
    elif 'ID' in df.columns:
        final_cols = base_cols + ['ID']
        print(f"    ℹ️ [Type] 识别为 I-V 数据 (包含 ID)")
    else:
        print(f"    ⚠️ [Loader] 未找到 ID 或 CGG 列，数据可能无效！")
        return df

    df = df[final_cols]

    before = len(df)
    df = df.drop_duplicates(subset=base_cols)
    print(f"    -> 加载完成: {len(df)} 点 (去重: {before - len(df)})")
    return df


def load_iv_split_by_page(filepath):
    """
    [IV Splitter] 把一个 IV .mea 文件按 Page 拆成：
      - idvg_low  : x=VGS 的 Page 中，固定 VDS 最小的那页
      - idvg_high : x=VGS 的 Page 中，固定 VDS 最大的那页（若只有一页则为空）
      - idvd      : x=VDS 的 Page（可能两页），合并到一个 df

    返回: (idvg_low_df, idvg_high_df, idvd_df)
    每个 df 列: VGS, VDS, VBS, ID
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"❌ [IV Splitter] 文件未找到: {filepath}")

    key_std = {
        'vgs': 'VGS', 'vg': 'VGS', 'g': 'VGS',
        'vds': 'VDS', 'vd': 'VDS', 'd': 'VDS',
        'vbs': 'VBS', 'vb': 'VBS', 'b': 'VBS',
        'ids': 'ID', 'id': 'ID',
        'w': 'W', 'l': 'L', 't': 'TEMP', 'nf': 'NF',
    }

    data_list = []
    page_meta = {}  # pid -> {axis_map, fixed_vars}
    current_page_vars = {}
    axis_map = {'x': None, 'y': None, 'p': None}
    current_curve_val = 0.0
    page_idx = -1

    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()

    for raw in lines:
        line = raw.strip()
        if not line or line.lower().startswith('condition') or line.startswith('#'):
            continue

        # Page
        if line.lower().startswith('page'):
            page_idx += 1
            current_page_vars = {}
            axis_map = {'x': None, 'y': None, 'p': None}

            paren = re.search(r'\((.*?)\)', line)
            if paren:
                for item in paren.group(1).split(','):
                    if '=' in item:
                        k, v = item.split('=', 1)
                        k = k.strip().lower()
                        v_l = v.strip().lower()
                        if k in axis_map and v_l in key_std:
                            axis_map[k] = key_std[v_l]

            brace = re.search(r'\{(.*?)\}', line)
            if brace:
                for item in brace.group(1).split(','):
                    if '=' in item:
                        k, v = item.split('=', 1)
                        std_k = key_std.get(k.strip().lower())
                        if std_k:
                            try:
                                current_page_vars[std_k] = float(v)
                            except:
                                pass

            page_meta[page_idx] = {
                'axis_map': axis_map.copy(),
                'fixed_vars': current_page_vars.copy(),
            }
            continue

        # curve
        if line.lower().startswith('curve'):
            val = re.search(r'\{\s*([-.0-9eE]+)\s*\}', line)
            if val:
                current_curve_val = float(val.group(1))
            continue

        # data
        parts = line.split()
        if len(parts) == 2:
            try:
                v1 = float(parts[0])
                v2 = float(parts[1])
            except ValueError:
                continue

            row = current_page_vars.copy()
            row['_PAGE_IDX'] = page_idx

            if axis_map['x']:
                row[axis_map['x']] = v1
            if axis_map['y']:
                row[axis_map['y']] = v2
            if axis_map['p']:
                row[axis_map['p']] = current_curve_val

            data_list.append(row)

    empty = pd.DataFrame(columns=['VGS', 'VDS', 'VBS', 'ID'])

    if not data_list:
        return empty, empty, empty

    df = pd.DataFrame(data_list)

    # 基础列兜底
    for col in ['VGS', 'VDS', 'VBS']:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)

    if 'ID' not in df.columns:
        raise ValueError(f"该文件不是 IV（缺少 ID 列）: {path.name}")

    df['ID'] = pd.to_numeric(df['ID'], errors='coerce')
    df = df.dropna(subset=['ID'])

    # ✅ 按 Page 去重，避免跨页误删
    df = df.drop_duplicates(subset=['_PAGE_IDX', 'VGS', 'VDS', 'VBS'])

    idvg_pages = []  # [(fixed_vds, df_page)]
    idvd_pages = []  # [df_page,...]

    for pid, g in df.groupby('_PAGE_IDX'):
        meta = page_meta.get(pid, {})
        am = meta.get('axis_map', {})
        fixed = meta.get('fixed_vars', {})

        x = am.get('x')
        y = am.get('y')

        g_simple = g[['VGS', 'VDS', 'VBS', 'ID']].copy().reset_index(drop=True)

        if x == 'VGS' and y == 'ID':
            fixed_vds = fixed.get('VDS', float(g_simple['VDS'].iloc[0]) if len(g_simple) else 0.0)
            idvg_pages.append((fixed_vds, g_simple))
        elif x == 'VDS' and y == 'ID':
            idvd_pages.append(g_simple)

    if idvg_pages:
        idvg_pages.sort(key=lambda t: t[0])
        idvg_low_df = idvg_pages[0][1]
        idvg_high_df = idvg_pages[-1][1] if len(idvg_pages) >= 2 else empty
    else:
        idvg_low_df, idvg_high_df = empty, empty

    idvd_df = pd.concat(idvd_pages, ignore_index=True) if idvd_pages else empty
    return idvg_low_df, idvg_high_df, idvd_df
