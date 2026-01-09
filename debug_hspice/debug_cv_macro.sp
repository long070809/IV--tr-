
        * CV Netlist (AC Method)
        .options numdgt=6 measdgt=6 ingold=2 post=2 dccap=1
        .option brief=1
        .temp 25.0
        .include 'C:/Users/long/AppData/Local/Temp/turbo_model_8c8ef919.l'

        .param W_dev = 0.001
        .param L_dev = 1e-05
        .param NF_dev = 100
        

        M1 d g s b nmos W=W_dev L=L_dev NF=NF_dev

        * 偏置: Vd=0, Vb=0
        Vd d 0 0
        Vs s 0 0
        Vb b 0 0
        Vg g 0 -5.5
        .dc Vg -5.5 5.5 0.1
        .probe dc Cgg_wave=lx18(m1)
        .print dc Cgg_text=lx18(m1)
        .end
