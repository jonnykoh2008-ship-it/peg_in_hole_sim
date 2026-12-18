"""A-3 supplement: pad normal force, contact/actuator settings (grip_check) and creep vs hold time."""
import sys, copy, numpy as np
from scripts.measure.v1 import measure_a3 as M
from pih.sim.peg_task import pin_geometry
m=M.build_task()
for mode in ('upright','lying'):
  for noslip in (0, 20):
    d0,d=M.capture(m,12,mode)
    m.opt.noslip_iterations=noslip
    data=copy.copy(d0); rig=M.Rig(m,data)
    rig.move_to_tip_z(0.0015)
    tip0,_=M.in_hand(data)
    out=[]
    for k in range(12):  # 12 x 10 ticks = 4.8 s at constant lead 0.6 mm
        w=rig.hold(np.array([0,0,-0.0006]),ticks=10)
        tip,_=M.in_hand(data); c=M.contact_sum(m,data)
        out.append((round((k+1)*0.4,1), round(float(np.linalg.norm(tip-tip0))*1000,3), round(float(w[2]),2), round(c['floor_f'],2)))
    m.opt.noslip_iterations=0
    print(mode,'noslip',noslip,'(t s, in-hand slip mm, est Fz, floor N):', out[0], out[2], out[5], out[11])
