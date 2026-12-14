"""Plot recorded results only; missing inputs are reported, never fabricated."""
import argparse, csv, json, math
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def num(v):
    try:
        x=float(v); return x if math.isfinite(x) else None
    except (ValueError,TypeError): return None

def build(report, output, stochastic=None, instance=None, initial=None, optimized=None, convergence=None, battery=None):
    report=Path(report); out=Path(output); out.mkdir(parents=True,exist_ok=True)
    manifest={}
    def save(name,fig):
        for ext in ('png','pdf'): fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig); manifest[name]='created'
    def skip(name,reason): manifest[name]=reason
    def bars(name,labels,values,ylabel,title):
        pairs=[(l,v) for l,v in zip(labels,values) if v is not None]
        if not pairs: return skip(name,'No valid observations')
        fig,ax=plt.subplots(figsize=(8,4)); ax.bar([p[0] for p in pairs],[p[1] for p in pairs]); ax.set(ylabel=ylabel,title=title); ax.tick_params(axis='x',rotation=25); ax.axhline(0,linewidth=.7); save(name,fig)
    rows=read(report/'algorithm_summary.csv') if (report/'algorithm_summary.csv').exists() else []
    for name,key,label in [('cost_comparison','mean_cost','Mean cost'),('runtime_comparison','mean_seconds','Mean seconds')]:
        bars(name,[r['algorithm'] for r in rows],[num(r.get(key)) for r in rows],label,'Complete paired groups only')
    bench=read(report/'small_instances_benchmark.csv') if (report/'small_instances_benchmark.csv').exists() else []
    valid=[r for r in bench if r.get('run_status')=='success']
    bars('reference_deviation',[f"{r['instance']} / {r['algorithm']} / {r['seed']}" for r in valid],[num(r.get('signed_reference_deviation_percent')) for r in valid],'Signed deviation (%)','Published reference; model equivalence unverified')
    fig,ax=plt.subplots(figsize=(7,4)); labels=[]; rec=[]; fail=[]
    if stochastic:
        for p in sorted(Path(stochastic).glob('*/trials.csv')):
            data=read(p); label=p.parent.name; complete=[r for r in data if r.get('success','').lower()=='true' and num(r.get('total_cost')) is not None]
            vals=sorted(float(r['total_cost']) for r in complete)
            if vals: ax.step(vals,[(i+1)/len(vals) for i in range(len(vals))],where='post',label=f'{label} ({len(vals)}/{len(data)})')
            labels.append(label); costs=[num(r.get('recourse_cost')) for r in complete]; rec.append(mean(costs) if costs and None not in costs else None)
            attempted=sum(float(r['attempted']) for r in data); fail.append(100*sum(float(r['failed']) for r in data)/attempted if attempted else None)
    if ax.lines:
        ax.set(xlabel='Realized cost',ylabel='Empirical cumulative probability',title='CDF conditional on completion'); ax.legend(); save('cdf',fig)
    else: plt.close(fig); skip('cdf','No completed trial records')
    bars('recourse_cost',labels,rec,'Mean recourse cost','Completed trials only')
    bars('failure_rate',labels,fail,'Failed attempts (%)','All recorded attempts')
    for name,path in [('initial_route',initial),('optimized_route',optimized)]:
        if not instance or not path: skip(name,'Instance or solution not supplied'); continue
        i=json.loads(Path(instance).read_text()); s=json.loads(Path(path).read_text()); coords={int(i.get('depot_id',0)):(i['depot']['x'],i['depot']['y'])}; coords.update({c['customer_id']:(c['x'],c['y']) for c in i['customers']})
        fig,ax=plt.subplots(figsize=(7,6))
        for p in s['vehicle_pairs']:
            route=p['truck_route']; xy=[coords[n] for n in route]; line,=ax.plot(*zip(*xy),'-o',label=f"Truck {p['pair_id']}")
            for d in p['sorties']:
                route=[d['launch_node'],*d['customers'],d['recovery_node']]; ax.plot(*zip(*(coords[n] for n in route)),'--',color=line.get_color())
        for n,(x,y) in coords.items(): ax.annotate(str(n),(x,y),fontsize=8)
        ax.set(title=name.replace('_',' ').title()+' (dashed: drone)',xlabel='X',ylabel='Y',aspect='equal'); ax.legend(); save(name,fig)
    if convergence:
        data=read(convergence); fig,ax=plt.subplots(); ax.plot([float(r['iteration']) for r in data],[float(r['best_cost']) for r in data]); ax.set(xlabel='Iteration (source-defined)',ylabel='Best cost',title='Recorded convergence'); save('convergence',fig)
    else: skip('convergence','Batch v50 does not persist history; supply iteration,best_cost CSV')
    if battery:
        data=read(battery); bars('battery_utilization',[r['sortie'] for r in data],[100*float(r['energy_wh'])/float(r['capacity_wh']) for r in data],'Battery used (%)','Recorded sortie energy')
    else: skip('battery_utilization','Supply sortie,energy_wh,capacity_wh CSV')
    (out/'visualization_manifest.json').write_text(json.dumps(manifest,indent=2)); return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--report',required=True); p.add_argument('--output',required=True)
    for k in ('stochastic','instance','initial','optimized','convergence','battery'): p.add_argument('--'+k)
    print(json.dumps(build(**vars(p.parse_args())),indent=2))
