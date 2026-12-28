"""Process verified pairs eagerly. Compute cross-block checks once both inputs are available."""
from pathlib import Path
import tempfile,time
import campaign as c, collect_pilot, edge, metrics, report, summarize
from metrics import mesh,intersect
root=Path(__file__).resolve().parents[1]
out=root/'merged'
out.mkdir(exist_ok=True)
if not (out/'cache').exists(): (out/'cache').symlink_to('../run/cache')
def neighbors(rows,lib,coords):
    for coord in sorted(coords):
        b=c.block(coord)
        for i in range(3):
            other=tuple(z+(j==i) for j,z in enumerate(coord))
            if other not in coords:continue
            name=c.block(other)
            for group in ('AB','CD'):
                a,d=[out/'pilot'/k/group/k for k in (b,name)]
                plane=c.read(a/'done.json')['core_stop_zyx'][i]*2+[0,480,0][i]
                for n in (90,91):
                    key=group+str(n)
                    row=rows[b][key]
                    if name in row: continue
                    if row['status']!='atlas':
                        row[name]={'missing_current':True,'neighbor':rows[name][key]['status']}
                        continue
                    p,t=mesh(a,n)[:2]
                    for m in [181-n,n]:
                        status=rows[name][group+str(m)]['status']
                        if status!='atlas':
                            if m==n:row[name]={'missing_neighbor':True,'status':status}
                            continue
                        q,f=mesh(d,m)[:2]
                        hits=len(intersect(lib,p,t,q,f)[0])
                        if m==n: row[name]=dict(seam=metrics.seam(p,q,2-i,plane),same_level_crossings=hits)
                        else:row[name+'_other_turn']=hits
        c.save(out/'pilot'/b/'geometry.json',rows[b])
def main():
    rows={}
    edges={}
    with tempfile.TemporaryDirectory() as td:
        lib=metrics.compile_kernel(Path(td))
        while True:
            done=len(list((root/'log').glob('1*.exit')))==9
            coords=[x for x in sorted(c.PILOT) if (root/'run/pilot'/c.block(x)/'paired.json').exists()]
            for x in coords:
                b=c.block(x)
                if b in rows:continue
                collect_pilot.select(out,[root/'run'])
                cache=out/'pilot'/b/'audit-r2.json'
                if not cache.exists():
                    print('start',b,flush=True)
                    row=metrics.measure(out,[x],lib)[b]
                    edge.PILOT={x}
                    edge.run(out)
                    c.save(cache,[row,c.read(out/'edges.json')])
                row,e=c.read(cache)
                rows[b]=row
                edges.update(e)
                print('ready',b,flush=True)
            if rows:
                neighbors(rows,lib,coords)
                c.save(out/'metrics.json',rows)
                c.save(out/'edges.json',edges)
                report.build(out)
                summarize.summarize(out)
            if done:break
            time.sleep(18)
        if len(rows)==9:c.save(out/'references.json',metrics.references(out))
        print('finished',len(rows),flush=True)
if __name__=='__main__': main()
