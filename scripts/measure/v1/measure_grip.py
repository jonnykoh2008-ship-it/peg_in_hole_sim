"""A-3 supplement: pad normal force, contact/actuator settings (grip_check) and creep vs hold time."""
import sys, numpy as np, mujoco as mj
from pih.expert import expert_search as es
from pih.sim.peg_task import build_task
m=build_task()
print("== pad / pin geoms")
for g in range(m.ngeom):
    n=m.geom(g).name
    if 'pad' in n or n=='pin':
        print(f"  {n:12s} condim={m.geom_condim[g]} friction={np.round(m.geom_friction[g],4)} solref={np.round(m.geom_solref[g],4)} solimp={np.round(m.geom_solimp[g][:3],3)} priority={m.geom_priority[g]} size={np.round(m.geom_size[g]*1000,2)}mm")
print("== actuators")
for a in range(m.nu):
    print(f"  {m.actuator(a).name:18s} trn={m.actuator_trntype[a]} gain={np.round(m.actuator_gainprm[a][:3],4)} bias={np.round(m.actuator_biasprm[a][:3],4)} ctrlrange={m.actuator_ctrlrange[a]} forcerange={m.actuator_forcerange[a]} forcelimited={m.actuator_forcelimited[a]} gear={m.actuator_gear[a][0]}")
print("== opt: cone", m.opt.cone, "impratio", m.opt.impratio, "noslip", m.opt.noslip_iterations)
pin=m.geom('pin').id; f6=np.zeros(6)
def pad_forces(d):
    out={'left_pad':[0.0,0.0,0],'right_pad':[0.0,0.0,0]}
    for i,c in enumerate(d.contact):
        if pin not in c.geom: continue
        o=c.geom[1] if c.geom[0]==pin else c.geom[0]
        b=m.body(m.geom_bodyid[o]).name
        if b in out:
            mj.mj_contactForce(m,d,i,f6); out[b][0]+=f6[0]; out[b][1]+=np.hypot(f6[1],f6[2]); out[b][2]+=1
    return out
for mode in ('upright','lying'):
    rec={}
    def obs(arm,a):
        if arm.phase in ('lift','transfer','S0','S4') and arm.phase not in rec:
            pf=pad_forces(arm.data)
            rec[arm.phase]=(pf, float(arm.data.actuator_force[6]), float(arm.data.ctrl[6]))
    es.run(m,12,obs,mode=mode)
    print(f"== {mode}: first tick of phase -> pad normal N, tangential N, #contacts | gripper actuator force | ctrl")
    for k,(pf,af,c) in rec.items():
        print(f"  {k:9s} L N={pf['left_pad'][0]:6.2f} T={pf['left_pad'][1]:5.2f} n={pf['left_pad'][2]}  R N={pf['right_pad'][0]:6.2f} T={pf['right_pad'][1]:5.2f} n={pf['right_pad'][2]} | act={af:6.3f} ctrl={c:.0f}")
