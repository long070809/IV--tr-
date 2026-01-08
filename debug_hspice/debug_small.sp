
* User Customized IV Netlist
.option post=1 nomod brief
.temp 25.0
.include 'C:/Users/long/AppData/Local/Temp/turbo_model_b0447994.l'


* 这里的 W_dev 是单指宽度
.param W_dev = 2.2e-07
.param L_dev = 6e-07
.param NF_dev = 1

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
