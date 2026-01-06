
.model nmos nmos
***** Flag Parameter ***
+level = 54                    version = 4.3                 binunit = 1                   
+paramchk = 1                  mobmod = 0                    capmod = 2                    
+rdsmod = 0                    igcmod = 0                    igbmod = 0                    
+rbodymod = 0                  trnqsmod = 0                  acnqsmod = 0                  
+fnoimod = 1                   tnoimod = 0                   diomod = 1                    
+tempmod = 0                   permod = 1                    geomod = 1                    
***** Geometry Range Parameter ***
+lmin = 6E-7                 lmax = 20E-7                 wmin = 6E-7                 
+wmax = 20E-7                 
***** Process Parameter ***
+epsrox = 3.9                  toxe = 1.57468e-08                   xj = 1.5E-7                   
+ndep = 1.38945e+17                 ngate = 5.03097e+19                     nsd = 1E20                    
+rsh = 8                       rshg = 0.4                    phin = 0                      
***** dW and dL Parameter ***
+wint = -1.01362e-07                      wl = 0                        wln = 1                       
+ww = 0                        wwn = 1                       wwl = 0                       
+lint = 8.91287e-08           ll = 4.881148E-18             lln = 1                       
+lw = 5.707755E-16             lwn = 1                       lwl = 0                       
+dwg = -2.04972e-08                       dwb = -3.06373e-08                       xl = 0                        
+xw = 0                        
*****Layout-Dependent Parasitics Model Parameter ***
+dmcg = 0                      dmci = 0                      dmdg = 0                      
+dmcgt = 0                     dwj = 0                       xgw = 0                       
+xgl = 0                       ngcon = 1                     
***** Vth Related  Parameter ***
+vth0 = 0.764042               vfb = -1                      k1 = 0.887156                 
+k2 = 0.0131024              k3 = 1.86314                       k3b = 2.40558                       
+w0 = 7.46662e-08                   lpe0 = 1.16034e-07            lpeb = 1.402742E-7            
+dvtp0 = 0                     dvtp1 = 0                     dvt0 = 9.30837               
+dvt1 = 0.448627             dvt2 = 2.319851E-3            dvt0w = 8.96249                     
+dvt1w = 7.92393e+06                 dvt2w = -0.0317141                
***** Mobility Related Parameter ***
+u0 = 0.0444188               ua = -8.0525e-10              ub = 5.49506e-18                    
+uc = 1.26459e-10            vsat = 69803.9             a0 = 0.572424                 
+ags = 0.137156                 b0 = 3.09653e-07                        b1 = 4.88028e-08                        
+keta = -5.82135E-2            a1 = 0                        a2 = 1                        
+rdsw = 1348.02             rdswmin = 0                   rdw = 100                     
+rdwmin = 0                    rsw = 100                     rswmin = 0                    
+prwb = 0.141495           prwg = 0.485761           wr = 1                        
***** Subthreshold Related Parameter ***
+voff = -0.077823            voffl = 0                     minv = 0                      
+nfactor = 0.586086            eta0 = 0.042474               etab = -5.74361E-2            
+dsub = 0.525006               cit = 0                       cdsc = 3.101037E-4            
+cdscb = 2.553443E-3           cdscd = 0                     
***** Output Resistance Related Parameter ***
+pclm = 0.185358               pdiblc1 = 0.382538          pdiblc2 = 1.24454E-2          
+pdiblcb = -5E-3               drout = 0.492959              pscbe1 = 8.14E8               
+pscbe2 = 5E-8                 pvag = 2.351921               delta = 2.06126E-2            
+fprout = 0.2                  pdits = 0.2                   pditsl = 2.3E6                
+pditsd = 0.23                 lambda = 4E-10                vtl = 2E5                     
+lc = 5E-9                     xn = 6                        alpha0 = 0.074                
+alpha1 = 5E-3                 beta0 = 0                     
***** Gate Dielectric Tunneling Current ***
+aigbacc = 0.012               bigbacc = 2.8E-3              cigbacc = 2E-3                
+nigbacc = 1                   aigbinv = 0.014               bigbinv = 4E-3                
+cigbinv = 4E-3                eigbinv = 1.1                 nigbinv = 3                   
+aigc = 0.012                  bigc = 2.8E-3                 cigc = 2E-3                   
+aigsd = 0.012                 bigsd = 2.8E-3                cigsd = 2E-3                  
+dlcig = 0                     nigc = 1                      poxedge = 1                   
+pigcd = 1                     ntox = 1                      toxref = 3E-9                 
***** GIDL Effect Parameters ***
+agidl = 0                     bgidl = 2.3E9                 cgidl = 0.5                   
+egidl = 0.8                   
***** Flicker Noise Model Parameter ***
+rnoia = 0.577                 rnoib = 0.37                  
***** Capacitance Parameter ***
+xpart = 0                     cgso = 0                      cgdo = 0                      
+cgbo = 0                      ckappas = 0.6                 ckappad = 0.6                 
+noff = 2.45776                      voffcv = -0.112738                    acde = 0.692097                      
+moin = 6.40017                     cgsl = 0                      cgdl = 0                      
***** Souce/Drain Junction Diode Model Parameter ***
+ijthsrev = 0.1                ijthdrev = 0.1                ijthsfwd = 0.1                
+ijthdfwd = 0.1                xjbvs = 1                     xjbvd = 1                     
+bvs = 10                      bvd = 10                      jss = 1E-4                    
+jsd = 1E-4                    jsws = 0                      jswd = 0                      
+jswgs = 0                     jswgd = 0                     cjs = 5E-4                    
+cjd = 5E-4                    mjs = 0.5                     mjd = 0.5                     
+mjsws = 0.33                  mjswd = 0.33                  cjsws = 5E-10                 
+cjswd = 5E-10                 cjswgs = 5E-10                cjswgd = 5E-10                
+mjswgs = 0.33                 mjswgd = 0.33                 pbs = 1                       
+pbd = 1                       pbsws = 1                     pbswd = 1                     
+pbswgs = 1                    pbswgd = 1                    
**** RF Model Related Parameter ***
+xrcrg1 = 12                   xrcrg2 = 1                    rbpb = 50                     
+rbpd = 50                     rbps = 50                     rbdb = 50                     
+rbsb = 50                     gbmin = 1E-12                 
***** Temperature coefficient ***
+tnom = 27                     ute = -1.5                    kt1 = -0.11                   
+kt1l = 0                      kt2 = 0.022                   ua1 = 4.31E-9                 
+ub1 = -7.61E-18               uc1 = -5.6E-11                at = 3.3E4                    
+prt = 0                       njs = 1                       njd = 1                       
+xtis = 3                      xtid = 3                      tpb = 0                       
+tpbsw = 0                     tpbswg = 0                    tcj = 0                       
+tcjsw = 0                     tcjswg = 0                    
***** Stress Effect Related Parameter ***
+saref = 5E-6                  sbref = 5E-6                  wlod = 0                      
+ku0 = 0                       kvsat = 0                     kvth0 = 0                     
+tku0 = 0                      llodku0 = 0                   wlodku0 = 0                   
+llodvth = 0                   wlodvth = 0                   lku0 = 0                      
+wku0 = 0                      pku0 = 0                      lkvth0 = 0                    
+wkvth0 = 0                    pkvth0 = 0                    stk2 = 0                      
+lodk2 = 1                     steta0 = 0                    lodeta0 = 1                   
