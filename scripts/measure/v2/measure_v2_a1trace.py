import sys, json, numpy as np
from pih.expert import expert_search as es
from scripts.measure.v1 import measure_a1 as a1
from pih.sim import world_v2
from scripts.measure.v2 import measure_v2_stage4 as s4
for pose,val in s4.nominal_v2().items(): es.NOMINAL[pose]=val
m=world_v2.build('P2','C3'); out=[]
for seed in (50,64,79):
    res,rows,marks=a1.trace(m,seed,'lying')
    pad=[r['pad_l'] or r['pad_r'] for r in rows]; last=max(i for i,p in enumerate(pad) if p); tl=rows[last]['t']
    pts={'before_open':marks['before_open'],'last_pad_contact':tl,'release+0.5s':min(tl+0.5,rows[-1]['t'])}
    s={k:a1.snapshot(rows,t) for k,t in pts.items()}
    out.append(dict(seed=seed, outcome=res.outcome, final=res.error_mm, points={k:{f:v[f] for f in a1.FIELDS} for k,v in s.items()}))
    print(seed,res.outcome,'final %.4f'%res.error_mm, ' | '.join(f"{k}: err {v['err']:.3f} z {v['tip_z']:.2f} tilt {v['tilt']:.2f} v {v['speed_xy']:.1f}" for k,v in s.items()))
json.dump(out,open('docs/results/review/v2/a1_trace_v2nominal.json','w'),indent=1,default=float)
