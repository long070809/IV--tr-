# -*- coding: utf-8 -*-
"""
[Spice Runner] 仿真核心执行模块
逻辑：
1. 接收 BSIM 参数 + 几何尺寸配置。
2. 动态修改模型卡 (Model Card)。
3. 根据模式 (IV/CV) 生成 HSpice 网表 (.sp)。
4. 调用 HSpice 执行并生成 .lis。
5. 解析 .lis 数据并返回 DataFrame。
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

# 导入配置 (路径定义)
from config.turbo_settings import HSPICE_CMD, MODEL_CARD_PATH


# =============================================================================
# 1. 辅助函数
# =============================================================================
def convert_hspice_number(val_str):
    """解析 10m, 5u 等 HSpice 数值后缀"""
    if not isinstance(val_str, str): return float(val_str)
    val_str = val_str.lower().strip()
    try:
        return float(val_str)
    except:
        match = re.match(r"([-.0-9eE]+)([a-z]+)", val_str)
        if not match: return 0.0
        num, suffix = float(match.group(1)), match.group(2)
        multipliers = {'m': 1e-3, 'u': 1e-6, 'n': 1e-9, 'p': 1e-12, 'k': 1e3, 'x': 1e6, 'g': 1e9,'f': 1e-15,'a': 1e-18}
        for k, v in multipliers.items():
            if suffix.startswith(k): return num * v
        return num


def _patch_model_card(raw_content, params):
    """将 TuRBO 生成的参数写入模型卡字符串"""
    content = raw_content
    # 替换 BSIM 参数 (如 vth0 = 0.5)
    for key, val in params.items():
        # 正则查找 "key = value" 或 "key=value"
        pattern = re.compile(fr"(\b{key}\b\s*=\s*)(['\"]?[\d\.\+\-eE]+['\"]?)", re.IGNORECASE)
        if pattern.search(content):
            content = pattern.sub(fr"\g<1>{val:.6g}", content)
    return content


# =============================================================================
# 2. 网表生成器 (核心逻辑)
# =============================================================================
def generate_netlist(model_path, sim_config, mode='IV'):
    """
    根据你的要求生成网表。
    sim_config: 包含 {'W':..., 'L':..., 'temp':...} 的字典
    """
    # 1. 提取动态参数 (这就是你问的 device_config.get 的来源)
    w_val = sim_config.get('W', 10e-6)
    l_val = sim_config.get('L', 10e-6)
    temp_val = sim_config.get('TEMP', 25.0)
    nf_val = sim_config.get('nf', 1)  # Finger数量
    model_name = 'nmos'  # 假设模型名叫 nmos，也可以从 config 读

    # 2. 计算 Finger 宽度 (BSIM 需要单指宽度)
    # 你的 .mea 里 W=1000u 通常指总宽。HSpice 中 W=1000u NF=100 会变成巨型器件。
    # 所以这里做除法：单指 W = 总 W / NF
    #w_finger = w_val / nf_val
    w_finger = w_val
    # ================= 模式 A: 你的经典 IV 网表 =================
    if mode == 'IV':
        netlist = f"""
* User Customized IV Netlist
.option post=1 nomod brief
.temp {temp_val}
.include '{model_path}'


* 这里的 W_dev 是单指宽度
.param W_dev = {w_finger}
.param L_dev = {l_val}
.param NF_dev = {nf_val}

* 1. 定义虚拟扫描源 & 全局参数
* ===============================================================
V_scan_x node_x 0 0
V_scan_p node_p 0 0
* 2. 定义扫描参数初始值 (对应第一条曲线)
* ===============================================================
* Case 1 初始值: Output Curve
* X轴 (Vds): 0 ~ 5.5, 步长 0.05
.param vx_start = 0
.param vx_stop  = 5.5
.param vx_step  = 0.05

* P轴 (Vgs): 1 ~ 5, 步长 1 (正值)
.param vp_start = 1
.param vp_stop  = 5
.param vp_step  = 1

* ===============================================================
* 3. 参数化 DC 扫描
* ===============================================================
* 两台固定的信号发生器（虚拟源）
.dc V_scan_x vx_start vx_stop vx_step V_scan_p vp_start vp_stop vp_step

* ===============================================================
* 4. 器件实例
* ===============================================================
M1 d g 0 b nmos W=W_dev L=L_dev NF=NF_dev
.print dc i(M1)

* ===============================================================
* [Case 1] Output Characteristic: Vbs=0
* 配置: P轴代表 Vgs (正电压)
* ===============================================================
.title '1_Ids_Vds_Vgs_Vbs=0'
E_d d 0 node_x 0 1.0   $ X轴 -> Vds
E_g g 0 node_p 0 1.0   $ P轴 -> Vgs (正)
E_b b 0 vol='0'

* ===============================================================
* [Case 2] Output Characteristic: Vbs=-2
* 配置: Vds扫描改为粗步长 0.1
* ===============================================================
.alter
.title '2_Ids_Vds_Vgs_Vbs=-2'
* >>> 修改步长为 0.1 <<<
.param vx_step = 0.1

E_b b 0 vol='-2'
* E_d, E_g 保持不变

* ===============================================================
* [Case 3] Transfer Characteristic: Linear (Vds=0.05)
* 配置: P轴代表 Vbs (负电压), X轴代表 Vgs
* ===============================================================
.alter
.title '3_Ids_Vgs_Vbs_Vds=0.05'

* >>> X轴重设: Vgs 从 -0.3 到 5.5, 细步长 <<<
.param vx_start = -0.3
.param vx_stop  = 5.5
.param vx_step  = 0.05

* >>> P轴重设: Vbs 从 0 到 -2 (负值扫描!) <<<
* 这样 .lis 文件里 v_scan_p 就会显示 0, -1, -2
.param vp_start = 0
.param vp_stop  = -2
.param vp_step  = -1

* >>> 重新接线 (Mapping) <<<
E_d d 0 vol='0.05'      $ Vds 固定
E_g g 0 node_x 0 1.0    $ X轴 -> Vgs
E_b b 0 node_p 0 1.0    $ P轴 -> Vbs (增益改为 1.0，因为源本身就是负的了)

* ===============================================================
* [Case 4] Transfer Characteristic: Saturation (Vds=5)
* ===============================================================
.alter
.title '4_Ids_Vgs_Vbs_Vds=5'
* 参数沿用 Case 3 的设置 (负值扫描)

E_d d 0 vol='5'         $ 修改 Vds 为 5V

.end
"""

    # ================= 模式 B: C-V 网表 (Cgg) =================
    elif mode == 'CV':
        netlist = f"""
        * CV Netlist (AC Method)
        .options numdgt=6 measdgt=6 ingold=2 post=2 dccap=1
        .option brief=1
        .temp {temp_val}
        .include '{model_path}'

        .param W_dev = {w_finger}
        .param L_dev = {l_val}
        .param NF_dev = {nf_val}
        

        M1 d g s b {model_name} W=W_dev L=L_dev NF=NF_dev

        * 偏置: Vd=0, Vb=0
        Vd d 0 0
        Vs s 0 0
        Vb b 0 0
        Vg g 0 -5.5
        .dc Vg -5.5 5.5 0.1
        .probe dc Cgg_wave=lx18(m1)
        .print dc Cgg_text=lx18(m1)
        .end
"""
    return netlist


# =============================================================================
# 3. 解析器 (Parser)
# =============================================================================
# spice/spice_runner.py

# spice/spice_runner.py

# spice/spice_runner.py

def parse_output(lis_path, mode='IV'):
    """
    [终极稳健版 + 尸检报告] HSPICE .lis 解析器
    1. 不依赖正则抓取 Title，直接全文搜索特征字符串。
    2. 如果解析失败，打印 .lis 尾部内容。
    """
    all_data = []

    try:
        with open(lis_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()

        # [新增] 快速检查 Error
        if 'error' in content.lower() or 'aborted' in content.lower():
            # print(f"⚠️ [HSpice Warning] 检测到 .lis 文件包含错误!")
            pass  # 继续尝试解析，或者在这里记录日志

        # ================= [分支 A] CV 模式 =================
        if mode == 'CV':
            lines = content.split('\n')
            is_reading = False
            data_pattern = re.compile(
                r"^\s*([+\-]?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?)\s+([+\-]?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?)")
            data_rows = []
            for line in lines:
                line = line.strip()
                if not line: continue
                if 'lx18' in line.lower() or 'cgg_text' in line.lower():
                    is_reading = True
                    continue
                if is_reading:
                    match = data_pattern.match(line)
                    if match:
                        try:
                            data_rows.append({'VGS': float(match.group(1)), 'CGG': abs(float(match.group(2)))})
                        except:
                            pass
                    else:
                        if re.match(r'[a-zA-Z]', line): is_reading = False

            if data_rows:
                df = pd.DataFrame(data_rows)
                df['VDS'] = 0.0
                df['VBS'] = 0.0
                return df[['VGS', 'VDS', 'VBS', 'CGG']]
            # CV 如果失败也会走下面的尸检

        # ================= [分支 B] IV 模式 =================
        else:
            block_definitions = [
                ('1_ids_vds_vgs_vbs=0', 'VBS', 0.0, 'IdVd'),
                ('2_ids_vds_vgs_vbs=-2', 'VBS', -2.0, 'IdVd'),
                ('3_ids_vgs_vbs_vds=0.05', 'VDS', 0.05, 'IdVg'),
                ('4_ids_vgs_vbs_vds=5', 'VDS', 5.0, 'IdVg')
            ]

            content_lower = content.lower()
            found_blocks = []

            for keyword, col_name, col_val, scan_mode in block_definitions:
                iter_matches = re.finditer(re.escape(keyword), content_lower)
                for m in iter_matches:
                    found_blocks.append({
                        'start': m.start(),
                        'config': (col_name, col_val, scan_mode)
                    })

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
                        if not line: continue

                        if 'v_scan_p' in line.lower():
                            m = p_pat.search(line)
                            if m:
                                try:
                                    current_p_val = convert_hspice_number(m.group(1).rstrip('*'))
                                except:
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
                                    except:
                                        pass
                            else:
                                if is_reading:
                                    if data_rows:
                                        df_tmp = pd.DataFrame(data_rows, columns=['X', 'ID', 'P_VAL'])
                                        df_tmp[col_name] = col_val

                                        if scan_mode == 'IdVg':
                                            df_tmp.rename(columns={'X': 'VGS', 'P_VAL': 'VBS'}, inplace=True)
                                        elif scan_mode == 'IdVd':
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
                        elif scan_mode == 'IdVd':
                            df_tmp.rename(columns={'X': 'VDS', 'P_VAL': 'VGS'}, inplace=True)
                        all_data.append(df_tmp)

    except Exception as e:
        print(f"❌ [Parser Error] {e}")
        return pd.DataFrame()

    # [关键修改] 如果解析结果为空，打印尸检报告
    if not all_data:
        # print(f"\n💀 [HSpice Autopsy] 解析结果为空！")
        # if os.path.exists(lis_path):
        # try:
        #     with open(lis_path, 'r', errors='ignore') as f:
        #         lines = f.readlines()
        #         # print(f"   .lis 文件最后 10 行内容:")
        #         # for line in lines[-10:]:
        #             # print(f"   {line.strip()}")
        # except: pass
        return pd.DataFrame()  # 返回空，由 Driver 处理重试

    final_df = pd.concat(all_data, ignore_index=True)
    for c in ['VGS', 'VDS', 'VBS', 'ID']:
        if c not in final_df.columns: final_df[c] = 0.0

    return final_df[['VGS', 'VDS', 'VBS', 'ID']]


def process_iv_df(df, mode):
    if mode == 'IdVg':
        df.rename(columns={'X': 'VGS', 'P_VAL': 'VBS'}, inplace=True)
    elif mode == 'IdVd':
        df.rename(columns={'X': 'VDS', 'P_VAL': 'VGS'}, inplace=True)
    return df


# =============================================================================
# 4. 主入口 (run_simulation)
# =============================================================================
def run_simulation(params_dict, sim_config):
    """
    [增强版] 执行 HSpice 仿真
    特性：
    1. UUID 文件名: 杜绝文件锁冲突。
    2. Retry 机制: 遇到 License 失败或空文件自动重试。
    3. 自动存档: 成功后将结果复制到 debug 目录。
    """
    geo_name = sim_config.get('name', 'unknown')
    mode = 'CV' if 'cv' in str(sim_config).lower() else 'IV'

    # Debug 目录
    debug_dir = Path("./debug_hspice")
    if not debug_dir.exists():
        debug_dir.mkdir(parents=True, exist_ok=True)

    # 临时目录
    temp_dir = Path(tempfile.gettempdir())

    # [关键修改] 重试循环 (最大重试 3 次)
    max_retries = 3
    for attempt in range(max_retries):

        # A. 生成唯一文件名 (UUID)
        unique_id = uuid.uuid4().hex[:8]
        sp_file = temp_dir / f"turbo_{geo_name}_{unique_id}.sp"
        lis_file = sp_file.with_suffix('.lis')
        model_temp = temp_dir / f"turbo_model_{unique_id}.l"

        try:
            if not Path(MODEL_CARD_PATH).exists():
                print(f"❌ 模型路径错误: {MODEL_CARD_PATH}")
                return pd.DataFrame()

            # 生成并写入模型卡
            raw_model = Path(MODEL_CARD_PATH).read_text(encoding='utf-8', errors='ignore')
            patched_model = _patch_model_card(raw_model, params_dict)
            model_temp.write_text(patched_model, encoding='utf-8')

            # 生成网表
            model_path_str = str(model_temp.resolve()).replace('\\', '/')
            netlist_content = generate_netlist(model_path_str, sim_config, mode=mode)
            sp_file.write_text(netlist_content, encoding='utf-8')

            # 运行 HSpice
            startupinfo = None
            if os.name == 'nt':
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

            cmd = [HSPICE_CMD, '-i', str(sp_file), '-o', str(lis_file)]

            # [关键修改] 增加 timeout，防止 HSpice 死锁
            subprocess.run(cmd,
                           stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL,
                           timeout=30,
                           startupinfo=startupinfo)
            print(f"*** [Attempt {attempt + 1}] HSpice finished. Checking file: {lis_file}")

            # B. 检查结果
            if lis_file.exists() and lis_file.stat().st_size > 0:
                print(f"*** [Attempt {attempt + 1}] .lis exists ({lis_file.stat().st_size} bytes). Parsing...")
                # 解析数据
                df = parse_output(lis_file, mode=mode)
                print(f"*** [Attempt {attempt + 1}] Parsed DF shape: {df.shape}")
                # [关键修改] 只有当解析出有效数据时才返回
                if not df.empty and df.shape[0] > 1:

                    # === 成功！存档到 Debug 目录 ===
                    try:
                        shutil.copy(sp_file, debug_dir / f"debug_{geo_name}.sp")
                        shutil.copy(lis_file, debug_dir / f"debug_{geo_name}.lis")
                        shutil.copy(model_temp, debug_dir / f"debug_{geo_name}.l")
                        df.to_csv(debug_dir / f"debug_{geo_name}.csv", index=False)
                        print(f"*** [Attempt {attempt + 1}] Archiving debug files...")  # [探针 4]
                    except:
                        pass
                    print(f"*** [Attempt {attempt + 1}] SUCCESS! Returning DF.")  # [探针 5]

                    # 成功返回后，finally 会清理临时文件
                    return df

                else:
                    # 虽然生成了文件，但解析出来是空的
                    print(f"⚠️ [Attempt {attempt+1}] 解析为空，准备重试...")
                    pass
            else:
                print(f"*** [Attempt {attempt+1}] .lis file missing or empty!") # [探针 7]
                pass

        except Exception as e:
            print(f"⚠️ [Attempt {attempt + 1}] 仿真异常: {e}")

        finally:
            # 清理本次的 UUID 临时文件
            try:
                if sp_file.exists(): sp_file.unlink()
                if lis_file.exists(): lis_file.unlink()
                if model_temp.exists(): model_temp.unlink()
            except:
                pass

        # [关键修改] 失败后深呼吸，等待 License 释放
        time.sleep(0.5 + attempt * 0.5)

    # 3次都失败
    print(f"❌ [Spice Failure] {geo_name} 连续 {max_retries} 次仿真失败！")
    return pd.DataFrame()