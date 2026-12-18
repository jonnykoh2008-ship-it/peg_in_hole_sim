import csv, json, multiprocessing as mp, sys
sys.path.insert(0,'.')
from concurrent.futures import ProcessPoolExecutor
import measure_v2_stage5 as s5, measure_v2_stage4 as s4, expert_search as es, world_v2
def init():
    s5._init('P2','C3')
    for pose,val in s4.nominal_v2().items(): es.NOMINAL[pose]=val
if __name__=='__main__':
    seeds=[int(r['seed']) for r in csv.DictReader(open('docs/results/double_split.csv')) if r['split']=='val']
    with ProcessPoolExecutor(2, mp_context=mp.get_context('spawn'), initializer=init) as ex:
        rows=list(ex.map(s5.job,[(s,m) for s in seeds for m in ('upright','lying')],chunksize=4))
    for m in ('upright','lying'):
        r=[x for x in rows if x['pose']==m]; f={}
        for x in r:
            if x['outcome']!='success': k=x['failure'] or 'seat>0.5mm'; f[k]=f.get(k,0)+1
        import numpy as np
        print('v2nominal',m,f"{sum(x['outcome']=='success' for x in r)}/{len(r)}",f,'err mean %.3f'%np.mean([x['err'] for x in r if x['outcome']=='success']))
    d=json.load(open('docs/results/review/v2/stage5_expert_val.json')); d['P2C3_v2nominal']=rows
    json.dump(d,open('docs/results/review/v2/stage5_expert_val.json','w'),indent=1)
