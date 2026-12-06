"""Analyze paired JSSP quality/runtime results without running solvers."""
import argparse
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median, mean
import math

ROOT = Path(__file__).resolve().parents[2]
HEURISTICS = {'spt','mwr','mor','est','fddmwr','random','nondelay_spt','nondelay_mwr','nondelay_fddmwr'}


def latest(kind):
    paths = list((ROOT / 'results/benchmark' / kind).glob('*/benchmark.csv'))
    if not paths:
        raise FileNotFoundError(f'No benchmark CSV for {kind}; specify --{kind}')
    return max(paths, key=lambda p: p.parent.name)


def write(path, rows):
    if not rows:
        return
    with path.open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def number(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def good(r):
    return (r['status'] in {'FEASIBLE','OPTIMAL'} and r['valid'].lower() == 'true'
            and r['complete'].lower() == 'true' and number(r['makespan']) is not None
            and float(r['makespan']) > 0 and number(r['runtime_ms']) is not None
            and float(r['runtime_ms']) >= 0)


def analyze(path, dataset):
    with path.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    seen = set()
    hashes = defaultdict(set)
    for r in rows:
        size = f"{r['jobs']}x{r['machines']}"
        name = r.get('instance') or size + ':seed=' + r['seed']
        hashes[name].add(r['instance_hash'])
        key = (name, r['method'], r['repeat'])
        if key in seen:
            raise ValueError(f'Duplicate experiment: {key}')
        seen.add(key)
        groups[(size,name,r['method'])].append(r)
    if any(len(v)!=1 or '' in v for v in hashes.values()):
        raise ValueError('Instance hash mismatch or missing hash')
    stats = []
    for (size,name,method), rs in sorted(groups.items()):
        ok = [r for r in rs if good(r)]
        ref = number(rs[0].get('reference_optimum')) or number(rs[0]['lower_bound'])
        c = median(float(r['makespan']) for r in ok) if ok else None
        t = median(float(r['runtime_ms']) for r in ok) if ok else None
        stats.append(dict(dataset=dataset,size=size,instance=name,method=method,runs=len(rs),feasible_runs=len(ok),
                          success_rate=len(ok)/len(rs),median_makespan=c,median_success_runtime_ms=t,
                          median_all_runtime_ms=median(float(r['runtime_ms']) for r in rs if number(r['runtime_ms']) is not None) if any(number(r['runtime_ms']) is not None for r in rs) else None,
                          reference=ref,gap_type='optimum' if dataset=='standard' else 'lower_bound',
                          gap_percent=100*(c/ref-1) if c is not None and ref else None,pareto=False))
    paired = []
    by_instance = defaultdict(list)
    for r in stats:
        by_instance[(r['size'],r['instance'])].append(r)
    for (size,name), rs in by_instance.items():
        # Only reliable configurations enter the main Pareto comparison.
        valid = [r for r in rs if r['success_rate']==1 and r['median_makespan'] is not None]
        for a in valid:
            a['pareto'] = not any(b['median_makespan'] <= a['median_makespan'] and b['median_success_runtime_ms'] <= a['median_success_runtime_ms'] and (b['median_makespan'] < a['median_makespan'] or b['median_success_runtime_ms'] < a['median_success_runtime_ms']) for b in valid)
        methods = {r['method']:r for r in valid}
        if not (HEURISTICS <= methods.keys() and 'gnn_optimized' in methods):
            continue
        h = min((methods[m] for m in HEURISTICS),key=lambda r:(r['median_makespan'],r['median_success_runtime_ms'],r['method']))
        g = methods['gnn_optimized']; c = g['median_makespan']; hc = h['median_makespan']
        o = methods.get('gnn_original')
        paired.append(dict(dataset=dataset,size=size,instance=name,best_heuristic=h['method'],heuristic_makespan=hc,gnn_makespan=c,
                           gnn_vs_best_percent=100*(c/hc-1),outcome='win' if c<hc else 'loss' if c>hc else 'tie',
                           portfolio_gain_percent=100*(hc-min(hc,c))/hc,heuristic_portfolio_runtime_ms=sum(methods[m]['median_success_runtime_ms'] for m in HEURISTICS),
                           optimized_runtime_ms=g['median_success_runtime_ms'],original_runtime_ms=o['median_success_runtime_ms'] if o else None,
                           speedup=o['median_success_runtime_ms']/g['median_success_runtime_ms'] if o and g['median_success_runtime_ms'] else None))
    return stats,paired


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--standard',type=Path)
    p.add_argument('--scalability',type=Path)
    p.add_argument('--output-dir',type=Path)
    a=p.parse_args()
    paths={'standard':a.standard or latest('standard_instances'),'scalability':a.scalability or latest('scalability')}
    stats=[]; paired=[]
    for kind,path in paths.items():
        print(f'Reading {kind}: {path}')
        s,r=analyze(path,kind); stats.extend(s); paired.extend(r)
    out=a.output_dir or ROOT/'results/benchmark/quality_runtime'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    write(out/'instance_method_metrics.csv',stats)
    write(out/'paired_gnn_comparison.csv',paired)
    write(out/'pareto_frontier.csv',[r for r in stats if r['pareto']])
    groups=defaultdict(list)
    for r in paired: groups[(r['dataset'],r['size'])].append(r)
    summary=[]
    for (kind,size),rs in groups.items():
        summary.append(dict(dataset=kind,size=size,instances=len(rs),wins=sum(r['outcome']=='win' for r in rs),ties=sum(r['outcome']=='tie' for r in rs),losses=sum(r['outcome']=='loss' for r in rs),mean_relative_gap_percent=mean(r['gnn_vs_best_percent'] for r in rs),mean_portfolio_gain_percent=mean(r['portfolio_gain_percent'] for r in rs)))
    write(out/'paired_summary.csv',summary)
    print(*summary,sep='\n')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('Matplotlib unavailable; CSV analysis is complete.')
    else:
        for (kind,name) in sorted({(r['dataset'],r['instance']) for r in stats}):
            rs=[r for r in stats if r['dataset']==kind and r['instance']==name and r['success_rate']==1 and r['median_success_runtime_ms'] and r['median_makespan'] is not None]
            if not rs: continue
            fig,ax=plt.subplots(figsize=(11,6))
            for r in rs:
                x=r['median_success_runtime_ms']; y=r['gap_percent']
                ax.scatter(x,y,marker='D' if r['pareto'] else 'o')
                ax.annotate(r['method'],(x,y),xytext=(4,4),textcoords='offset points',fontsize=8)
            front=sorted([r for r in rs if r['pareto']],key=lambda r:r['median_success_runtime_ms'])
            ax.plot([r['median_success_runtime_ms'] for r in front],[r['gap_percent'] for r in front],linestyle='--',alpha=.6)
            ax.set(xscale='log',xlabel='Median successful runtime (ms)',ylabel=f"Gap to {rs[0]['gap_type']} (%)",title=f'{kind}: {name}')
            ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out/f"{kind}_{name.replace(':','_').replace('=','_')}.png",dpi=150); plt.close(fig)
    print(f'Results: {out}')

if __name__=='__main__':
    main()
