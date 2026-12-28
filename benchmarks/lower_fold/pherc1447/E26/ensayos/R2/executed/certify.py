"""Fail closed. Verify the receipts, scientific outputs, repeated inputs and all exit codes."""
import csv
from pathlib import Path
import campaign as c
from campaign import read,block,save,digest,require

root=Path(__file__).resolve().parents[1]
def validate():
    out=root/'merged'
    pilot=root/'run/pilot'
    status={}
    compare={}
    data=read(out/'metrics.json')
    edges=read(out/'edges.json')
    before=root.parent/'merged'
    previous=read(before/'metrics.json')
    samples=[]
    for coord in sorted(c.PILOT):
        b=block(coord)
        log=root/'log'/('-'.join(map(str,coord))+'.exit')
        if not log.exists():continue
        status[b]=int(log.read_text())
        if status[b]:continue
        require(read(pilot/b/'paired.json')['blocks']==1,b)
        both=[]
        for group in ('AB','CD'):
            folder=pilot/b/group
            path=folder/b
            require(read(folder/'settings.json')['code']['fullrun.py']==digest(root/'run/retry-kit/tools/fullrun.py'),'runner')
            require(digest(path/'done.json')==read(folder/(b+'.sha256.json')),'receipt')
            d=c.verify(path,coord,c.LEVELS,digest(folder/'settings.json'))
            both.append(d)
            older=before/'pilot'/b/group/b if b in previous else root.parent/'retry/pilot'/b/group/b
            if not (older/'done.json').exists():
                older=root.parent/'diag/pilot'/b/group/b
            old=read(older/'done.json')
            require(all(old.get(k)==d.get(k) for k in ('field_sources','ct_sources','field_sha256','ct_sha256','range','input_lo_zyx','input_hi_zyx')),b)
            checks={}
            for k in d['output_sha256']:
                if k.endswith(('xyz.npy','owned.npy','mask.npy','normals.npy','ct0.npy','mesh.obj','atlas.npz')):
                    checks[k]=digest(older/k)==d['output_sha256'][k] if (older/k).is_file() else False
            if b in previous:require(all(checks.values()),(b,group,checks))
            compare[b+group]=dict(previously_paired=b in previous,identical=checks)
            for n in (90,91):
                turn=path/f'turn_-0{n}'
                level=d['levels'][str(-n)]
                row=dict(block=b,group=group,level=-n,status=level['status'])
                if (turn/'config.json').exists():
                    config=read(turn/'config.json')
                    require(config['fibre_align']=={'iterations':3600} and config['pitch_um']==8.64,'different solver')
                if (turn/'sheet/SHEET-EXTRACT.json').exists():
                    for label,src in [('old',older/f'turn_-0{n}'),('repeat',turn)]:
                        m=read(src/'sheet/SHEET-EXTRACT.json')['fibre_align']
                        row.update({label+'_'+key:m[key] for key in ('iterations','initial_energy','final_energy','grad_norm','stop_reason','flipped_faces','converged')})
                    require(row['old_initial_energy']==row['repeat_initial_energy'],'different initial state')
                samples.append(row)
        require(all(both[0].get(k)==both[1].get(k) for k in ('field_sources','ct_sources','ct_sha256','range')),b)
        if b in data and b in previous:
            for k,v in previous[b].items():
                if k in ('AB_crossings','CD_crossings','91','90'):require(data[b][k]==v,b)
                if k in ('AB90','AB91','CD90','CD91'):
                    for field in ('arms','stretch','ct_check','self_crossings','p95_dihedral_deg'):
                        require(data[b][k].get(field)==v.get(field),(b,k,field))
            for n in ('90','91'):
                key=b+'/-'+n
                require(edges[key]==read(before/'edges.json')[key],key)
    save(root/'reproducibility.json',compare)
    with (root/'solver.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in samples for k in r)))
        w.writeheader()
        w.writerows(samples)
    print(status,flush=True)
    names={block(x) for x in c.PILOT}
    complete=(set(status)==set(data)==names and not any(status.values()) and len(edges)==18 and len(samples)==36 and (out/'references.json').exists() and len(read(out/'references.json'))==16 and (out/'pooled.json').exists())
    save(root/'verification.json',dict(complete=complete,status=status,approved=False,continuous_turn=False))
    require(complete,'partial results')
if __name__=='__main__': validate()
