# -*- coding: utf-8 -*-#完成
"""
[Spice Runner] 仿真核心执行模块（支持 IV 三网表拆分）
- iv_task: 'idvg_low' / 'idvg_high' / 'idvd' / 'all'
"""
import os
import re
import shutil
import subprocess
import pandas as pd
from pathlib import Path
import tempfile
import uuid
import time

from config.turbo_settings import HSPICE_CMD, MODEL_CARD_PATH


# =============================================================================
# 1. 辅助函数
# =============================================================================
def convert_hspice_number(val_str):
    """解析 10m, 5u 等 HSpice 数值后缀"""
    if not isinstance(val_str, str):
        return float(val_str)
    s = val_str.lower().strip()
    try:
        return float(s)
    except Exception:
        match = re.match(r"([-.0-9eE]+)([a-z]+)", s)
        if not match:
            return 0.0
        num, suffix = float(match.group(1)), match.group(2)
        multipliers = {
            'm': 1e-3, 'u': 1e-6, 'n': 1e-9, 'p': 1e-12,
            'k': 1e3, 'x': 1e6, 'g': 1e9, 'f': 1e-15, 'a': 1e-18
        }
        for k, v in multipliers.items():
            if suffix.startswith(k):
                return num * v
        return num


def _patch_model_card(raw_content, params):
    """
    [核心逻辑] "精准手术刀"模式
    1. 接收原始文件内容 (raw_content)+
    2. 遍历 params 字典 (只包含当前需要修改的 active 参数 + 历史积累的最优参数)
    3. 在 raw_content 里找到对应的 "key=value"，原地替换数值
    4. 如果 raw_content 里找不到某个 key (说明是新加的)，则追加到 .model 行下方
    """
    content = raw_content

    # 记录哪些参数被成功替换了
    replaced_keys = set()

    for key, val in params.items():
        if val is None: continue

        # 🟢 正则替换：查找 "key = xxx" 或 "key=xxx"
        # \b 确保全字匹配 (防止 'vth0' 匹配到 'wvth0')
        # (['\"]?[\d\.\+\-eE]+['\"]?) 匹配原本的数值 (支持科学计数法)
        pattern = re.compile(fr"(\b{key}\b\s*=\s*)(['\"]?[\d\.\+\-eE]+['\"]?)", re.IGNORECASE)

        if pattern.search(content):
            # 原地替换数值，保留原本的格式/空格
            content = pattern.sub(fr"\g<1>{val:.6g}", content)
            replaced_keys.add(key)

    # 🔴 处理原文件中不存在的新参数 (Append 模式)
    # 如果你的 Stage_5 文件里已经有了所有参数，这步通常用不到，但为了防万一必须加上
    missing_keys = [k for k in params.keys() if k not in replaced_keys]

    if missing_keys:
        # 找到 .model 定义行，在下面插入新参数
        model_line_pattern = re.compile(r"(^\s*\.model\s+.*$)", re.MULTILINE | re.IGNORECASE)
        match = model_line_pattern.search(content)

        if match:
            # 在 .model 这一行后面，追加 + key=val
            insertion = ""
            for k in missing_keys:
                if params[k] is not None:
                    insertion += f"\n+ {k}={params[k]:.6g}"

            original_line = match.group(0)
            new_block = original_line + insertion
            content = content.replace(original_line, new_block, 1)
        else:
            # 找不到 .model 行（极少见），追加到文件末尾
            for k in missing_keys:
                if params[k] is not None:
                    content += f"\n.param {k}={params[k]:.6g}"

    return content


# =============================================================================
# 2. 网表生成器（支持三网表）
# =============================================================================
def generate_netlist(model_path, sim_config, mode='IV', iv_task='all'):
    """
    mode: 'IV' or 'CV'
    iv_task:
      - 'idvd'      : 输出特性（含 VBS=0 与 VBS=-2 两套，用 .alter）
      - 'idvg_low'  : 转移特性（VDS=0.05）
      - 'idvg_high' : 转移特性（VDS=5）
      - 'all'       : 你原来的四块全都跑（保留兼容）
    """
    w_val = sim_config.get('W', 100e-6)
    l_val = sim_config.get('L', 10e-6)
    temp_val = sim_config.get('TEMP', 25.0)
    nf_val = sim_config.get('nf', 1)
    m_val = sim_config.get('m', 10)
    model_name = 'nmos'

    w_finger = w_val  # 你原本这么用，我不强行改

    if mode == 'CV':
        return f"""
* CV Netlist (AC Method)
.options numdgt=6 measdgt=6 ingold=2 post=2 dccap=1
.option brief=1
.temp {temp_val}
.include '{model_path}'

.param W_dev = {w_finger}
.param L_dev = {l_val}
.param NF_dev = {nf_val}
.param M_dev = {m_val}

M1 d g s b {model_name} W=W_dev L=L_dev NF=NF_dev M=M_dev
Vd d 0 0
Vs s 0 0
Vb b 0 0
Vg g 0 -1.98

.dc Vg -1.98 1.98 0.03
.probe dc Cgg_wave=lx18(m1)
.print dc Cgg_text=lx18(m1)
.end
"""

        # ===================== IV (Corrected Steps) =====================
        # 通用扫描源
    header = f"""
* User Customized IV Netlist (Split)
.option post=1 nomod brief
.temp {temp_val}
.include '{model_path}'

.param W_dev = {w_finger}
.param L_dev = {l_val}
.param NF_dev = {nf_val}

V_scan_x node_x 0 0
V_scan_p node_p 0 0

M1 d g 0 b {model_name} W=W_dev L=L_dev NF=NF_dev
.print dc i(M1)
"""

    # ---- idvd：输出特性，两套 VBS ----
    if iv_task == 'idvd':
        return header + f"""
* X轴: Vds 0~1.98 (步长0.03)
.param vx_start = 0
.param vx_stop  = 1.98
.param vx_step  = 0.03

* P轴: Vgs 0.6~1.8 (步长0.3)
.param vp_start = 0.6
.param vp_stop  = 1.8
.param vp_step  = 0.3

.dc V_scan_x vx_start vx_stop vx_step V_scan_p vp_start vp_stop vp_step

.title '1_Ids_Vds_Vgs_Vbs=0'
E_d d 0 node_x 0 1.0
E_g g 0 node_p 0 1.0
E_b b 0 vol='0'

.alter
.title '2_Ids_Vds_Vgs_Vbs=-1.8'
* 数据文件中第二个Vbs条件是 -1.8V
E_b b 0 vol='-1.8'
.end
"""

    # ---- idvg_low：转移特性 VDS=0.05 ----
    if iv_task == 'idvg_low':
        return header + f"""
* X轴: Vgs -0.3~1.98 (步长0.03)
.param vx_start = -0.3
.param vx_stop  = 1.98
.param vx_step  = 0.03

* P轴: Vbs 0~-1.8 (步长-0.45)
.param vp_start = 0
.param vp_stop  = -1.8
.param vp_step  = -0.45

.dc V_scan_x vx_start vx_stop vx_step V_scan_p vp_start vp_stop vp_step

.title '3_Ids_Vgs_Vbs_Vds=0.05'
E_d d 0 vol='0.05'
E_g g 0 node_x 0 1.0
E_b b 0 node_p 0 1.0
.end
"""

    # ---- idvg_high：转移特性 VDS=1.8 (原为5V，已修正) ----
    if iv_task == 'idvg_high':
        return header + f"""
* X轴: Vgs -0.3~1.98 (步长0.03)
.param vx_start = -0.3
.param vx_stop  = 1.98
.param vx_step  = 0.03

* P轴: Vbs 0~-1.8 (步长-0.45)
.param vp_start = 0
.param vp_stop  = -1.8
.param vp_step  = -0.45

.dc V_scan_x vx_start vx_stop vx_step V_scan_p vp_start vp_stop vp_step

.title '4_Ids_Vgs_Vbs_Vds=1.8'
* 数据显示高压扫描是在 Vds=1.8V (N18工艺)
E_d d 0 vol='1.8'
E_g g 0 node_x 0 1.0
E_b b 0 node_p 0 1.0
.end
"""

    # ---- all：四合一，严格匹配步长 ----
    return header + f"""
* 初始设置: Case 1 (Id-Vd, Vbs=0)
* X轴: Vds
.param vx_start = 0
.param vx_stop  = 1.98
.param vx_step  = 0.03
* P轴: Vgs
.param vp_start = 0.6
.param vp_stop  = 1.8
.param vp_step  = 0.3

.dc V_scan_x vx_start vx_stop vx_step V_scan_p vp_start vp_stop vp_step

.title '1_Ids_Vds_Vgs_Vbs=0'
E_d d 0 node_x 0 1.0
E_g g 0 node_p 0 1.0
E_b b 0 vol='0'

.alter
.title '2_Ids_Vds_Vgs_Vbs=-1.8'
* Case 2: Id-Vd, Vbs=-1.8
E_b b 0 vol='-1.8'

.alter
.title '3_Ids_Vgs_Vbs_Vds=0.05'
* Case 3: Id-Vg (Low), Vds=0.05
* 切换扫描范围
* X轴: Vgs
.param vx_start = -0.3
.param vx_stop  = 1.98
.param vx_step  = 0.03
* P轴: Vbs
.param vp_start = 0
.param vp_stop  = -1.8
.param vp_step  = -0.45

E_d d 0 vol='0.05'
E_g g 0 node_x 0 1.0
E_b b 0 node_p 0 1.0

.alter
.title '4_Ids_Vgs_Vbs_Vds=1.8'
* Case 4: Id-Vg (High), Vds=1.8
E_d d 0 vol='1.8'
.end
"""


# =============================================================================
# 3. 解析器（你原来的 parse_output：保持逻辑，兼容三网表/双idvd）
# =============================================================================
def parse_output(lis_path, mode='IV'):
    all_data = []

    try:
        with open(lis_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()

        if mode == 'CV':
            lines = content.split('\n')
            is_reading = False
            data_pattern = re.compile(
                r"^\s*([+\-]?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?)\s+([+\-]?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?)"
            )
            data_rows = []
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                if 'lx18' in line.lower() or 'cgg_text' in line.lower():
                    is_reading = True
                    continue
                if is_reading:
                    match = data_pattern.match(line)
                    if match:
                        try:
                            data_rows.append({'VGS': float(match.group(1)), 'CGG': abs(float(match.group(2)))})
                        except Exception:
                            pass
                    else:
                        if re.match(r'[a-zA-Z]', line):
                            is_reading = False

            if data_rows:
                df = pd.DataFrame(data_rows)
                df['VDS'] = 0.0
                df['VBS'] = 0.0
                return df[['VGS', 'VDS', 'VBS', 'CGG']]

        # ===== IV =====
        block_definitions = [
            ('1_ids_vds_vgs_vbs=0',    'VBS',  0.0,  'IdVd'),
            ('2_ids_vds_vgs_vbs=-1.8',   'VBS', -1.8,  'IdVd'),
            ('3_ids_vgs_vbs_vds=0.05', 'VDS',  0.05, 'IdVg'),
            ('4_ids_vgs_vbs_vds=1.8',    'VDS',  1.8,  'IdVg')
        ]

        content_lower = content.lower()
        found_blocks = []
        for keyword, col_name, col_val, scan_mode in block_definitions:
            for m in re.finditer(re.escape(keyword), content_lower):
                found_blocks.append({'start': m.start(), 'config': (col_name, col_val, scan_mode)})

        if found_blocks:
            found_blocks.sort(key=lambda x: x['start'])

            for i, block in enumerate(found_blocks):
                start = block['start']
                end = found_blocks[i + 1]['start'] if i + 1 < len(found_blocks) else len(content)
                block_content = content[start:end]
                col_name, col_val, scan_mode = block['config']

                lines = block_content.split('\n')

                current_p_val = 0.0
                is_scanning = False
                is_reading = False
                data_rows = []

                p_pat = re.compile(r'v_scan_p\s*=\s*([0-9\.\+\-eE]+[a-zA-Z]*)', re.IGNORECASE)

                for line in lines:
                    line = line.strip()
                    if not line:
                        continue

                    if 'v_scan_p' in line.lower():
                        m = p_pat.search(line)
                        if m:
                            try:
                                current_p_val = convert_hspice_number(m.group(1).rstrip('*'))
                            except Exception:
                                pass

                    if 'volt' in line.lower() and 'current' in line.lower():
                        is_scanning = True
                        is_reading = False
                        data_rows = []
                        continue

                    if is_scanning:
                        if re.match(r'^\s*[+\-]?\d', line) or re.match(r'^\s*\.\d', line):
                            is_reading = True
                            parts = line.split()
                            if len(parts) >= 2:
                                try:
                                    vx = convert_hspice_number(parts[0])
                                    vy = convert_hspice_number(parts[1])
                                    data_rows.append([vx, vy, current_p_val])
                                except Exception:
                                    pass
                        else:
                            if is_reading:
                                if data_rows:
                                    df_tmp = pd.DataFrame(data_rows, columns=['X', 'ID', 'P_VAL'])
                                    df_tmp[col_name] = col_val

                                    if scan_mode == 'IdVg':
                                        df_tmp.rename(columns={'X': 'VGS', 'P_VAL': 'VBS'}, inplace=True)
                                    else:
                                        df_tmp.rename(columns={'X': 'VDS', 'P_VAL': 'VGS'}, inplace=True)

                                    all_data.append(df_tmp)
                                is_scanning = False
                                is_reading = False
                                data_rows = []

                if is_reading and data_rows:
                    df_tmp = pd.DataFrame(data_rows, columns=['X', 'ID', 'P_VAL'])
                    df_tmp[col_name] = col_val
                    if scan_mode == 'IdVg':
                        df_tmp.rename(columns={'X': 'VGS', 'P_VAL': 'VBS'}, inplace=True)
                    else:
                        df_tmp.rename(columns={'X': 'VDS', 'P_VAL': 'VGS'}, inplace=True)
                    all_data.append(df_tmp)

    except Exception as e:
        print(f"❌ [Parser Error] {e}")
        return pd.DataFrame()

    if not all_data:
        return pd.DataFrame()

    final_df = pd.concat(all_data, ignore_index=True)
    for c in ['VGS', 'VDS', 'VBS', 'ID']:
        if c not in final_df.columns:
            final_df[c] = 0.0

    return final_df[['VGS', 'VDS', 'VBS', 'ID']]


# =============================================================================
# 4. 主入口：run_simulation（新增 iv_task）
# =============================================================================
def run_simulation(params_dict, sim_config, mode=None, iv_task='all'):
    """
    mode: None / 'IV' / 'CV'
    iv_task: 'idvd'/'idvg_low'/'idvg_high'/'all'
    """
    geo_name = sim_config.get('name', 'unknown')

    if mode is None:
        # 用 geo_name 来判断更稳
        if 'cv' in str(geo_name).lower() or 'cv' in str(sim_config).lower():
            mode = 'CV'
        else:
            mode = 'IV'

    debug_dir = Path("./debug_hspice")
    debug_dir.mkdir(parents=True, exist_ok=True)

    temp_dir = Path(tempfile.gettempdir())

    max_retries = 3
    for attempt in range(max_retries):
        unique_id = uuid.uuid4().hex[:8]
        sp_file = temp_dir / f"turbo_{geo_name}_{iv_task}_{unique_id}.sp"
        lis_file = sp_file.with_suffix('.lis')

        # 🟢 临时模型文件 (这就是你说的"复制一份")
        model_temp = temp_dir / f"turbo_model_{unique_id}.l"

        try:
            # 1. 验证基准模型文件存在
            if not Path(MODEL_CARD_PATH).exists():
                print(f"❌ 基准模型文件不存在: {MODEL_CARD_PATH}")
                return pd.DataFrame()

            # 2. 读取基准文件 (Copy)
            raw_model = Path(MODEL_CARD_PATH).read_text(encoding='utf-8', errors='ignore')

            # 3. 执行"手术" (Modify) -> 生成临时模型
            # params_dict 包含了 current_best_params (历史) + active_params (当前尝试)
            patched_model = _patch_model_card(raw_model, params_dict)
            model_temp.write_text(patched_model, encoding='utf-8')

            # 4. 生成网表 (引用这个临时的、修改过的 .l 文件)
            model_path_str = str(model_temp.resolve()).replace('\\', '/')
            netlist_content = generate_netlist(model_path_str, sim_config, mode=mode, iv_task=iv_task)
            sp_file.write_text(netlist_content, encoding='utf-8')

            startupinfo = None
            if os.name == 'nt':
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

            hspice_env = os.environ.copy()
            hspice_env["OMP_NUM_THREADS"] = "1"
            cmd = [HSPICE_CMD, '-i', str(sp_file), '-o', str(lis_file)]

            subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
                startupinfo=startupinfo,
                env=hspice_env
            )

            if lis_file.exists() and lis_file.stat().st_size > 0:
                df = parse_output(lis_file, mode=mode)
                if not df.empty and df.shape[0] > 1:
                    # archive
                    try:
                        tag = f"{geo_name}_{iv_task}"
                        shutil.copy(sp_file, debug_dir / f"debug_{tag}.sp")
                        shutil.copy(lis_file, debug_dir / f"debug_{tag}.lis")
                        shutil.copy(model_temp, debug_dir / f"debug_{tag}.l")
                        df.to_csv(debug_dir / f"debug_{tag}.csv", index=False)
                    except Exception:
                        pass
                    return df
                else:
                    # 解析空，重试
                    pass

        except Exception as e:
            print(f"⚠️ [Attempt {attempt + 1}] 仿真异常: {e}")

        finally:
            try:
                if sp_file.exists():
                    sp_file.unlink()
                if lis_file.exists():
                    lis_file.unlink()
                if model_temp.exists():
                    model_temp.unlink()
            except Exception:
                pass

        time.sleep(0.5 + attempt * 0.5)

    print(f"❌ [Spice Failure] {geo_name} / {iv_task} 连续 {max_retries} 次仿真失败！")
    return pd.DataFrame()
