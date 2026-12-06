"""Module 07.2: structural generalization of a frozen scheduling policy."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import random
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from statistics import mean, median, pstdev
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'experiments/benchmark/05_benchmark_rollout_gnn.py'
PACKAGE = ROOT / 'external/unified-graph-rl-jssp/examples/20x20_model.tar.gz'
GROUPS = {
    'jobs': ['5x20', '10x20', '20x20', '30x20', '50x20'],
    'machines': ['20x5', '20x10', '20x20', '20x30', '20x50'],
    'square': ['5x5', '10x10', '20x20', '30x30', '50x50'],
}
SIZES = list(dict.fromkeys(s for group in GROUPS.values() for s in group))
METHODS = ['fddmwr', 'nondelay_mwr', 'nondelay_fddmwr', 'gnn_unrestricted', 'gnn_delta_0', 'gnn_nd_top3', 'mwr_nd_top3']


def key(r):
    return r['size'], int(r['seed']), int(r['repeat']), r['method']


def dimensions(size):
    j, m = map(int, size.split('x'))
    if min(j, m) < 1:
        raise ValueError('Positive dimensions required')
    return j, m


def summarize(rows, out, save, repeats, methods):
    grouped = {}
    for r in rows:
        grouped.setdefault((r['size'], int(r['seed']), r['method']), []).append(r)
    metrics = []
    for (size, seed, method), g in grouped.items():
        if len(g) != repeats:
            continue
        metrics.append(dict(size=size, seed=seed, method=method, runs=len(g),
                            makespan=median(float(r['makespan']) for r in g),
                            runtime_ms=median(float(r['runtime_ms']) for r in g),
                            lb_gap_percent=median(float(r['lower_bound_gap_percent']) for r in g)))
    save(out/'instance_metrics.csv', metrics)
    lookup = {(r['size'], r['seed'], r['method']): r for r in metrics}
    paired = []
    for (size, seed, method), r in lookup.items():
        if not all((size, seed, m) in lookup for m in methods):
            continue
        best = min(lookup[size, seed, m]['makespan'] for m in METHODS[:3])
        original = lookup[size, seed, 'gnn_unrestricted']['makespan']
        rollout = lookup.get((size, seed, 'mwr_nd_top3'))
        anchor = lookup.get(('20x20', seed, method))
        paired.append(dict(**r, gap_vs_best_simple_percent=100*(r['makespan']/best-1),
                           improvement_vs_original_percent=100*(1-r['makespan']/original),
                           gap_vs_mwr_rollout_percent=100*(r['makespan']/rollout['makespan']-1) if rollout else '',
                           lb_gap_change_vs_20x20_pp=r['lb_gap_percent']-anchor['lb_gap_percent'] if anchor else ''))
    save(out/'paired.csv', paired)
    summary = []
    for size, method in dict.fromkeys((r['size'], r['method']) for r in paired):
        g = [r for r in paired if r['size']==size and r['method']==method]
        gaps = [r['gap_vs_mwr_rollout_percent'] for r in g if r['gap_vs_mwr_rollout_percent']!='']
        j,m = dimensions(size)
        summary.append(dict(size=size, jobs=j, machines=m, operations=j*m, job_machine_ratio=j/m,
                            method=method, instances=len(g), mean_makespan=mean(r['makespan'] for r in g),
                            mean_runtime_ms=mean(r['runtime_ms'] for r in g),
                            mean_lb_gap_percent=mean(r['lb_gap_percent'] for r in g),
                            mean_gap_vs_best_simple_percent=mean(r['gap_vs_best_simple_percent'] for r in g),
                            mean_improvement_vs_original_percent=mean(r['improvement_vs_original_percent'] for r in g),
                            mean_gap_vs_mwr_rollout_percent=mean(gaps) if gaps else '',
                            wins_vs_mwr_rollout=sum(x < 0 for x in gaps), ties_vs_mwr_rollout=sum(x == 0 for x in gaps),
                            losses_vs_mwr_rollout=sum(x > 0 for x in gaps)))
    save(out/'summary.csv', summary)
    group_rows = [dict(group=name, **r) for name, sizes in GROUPS.items() for r in summary if r['size'] in sizes]
    save(out/'structure_groups.csv', group_rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sizes', nargs='+', default=SIZES)
    p.add_argument('--seeds', nargs='+', type=int, default=list(range(42,47)))
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--no-rollout', action='store_true', help='Run only the five direct scheduling methods')
    p.add_argument('--reference-csv', type=Path)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--status', action='store_true')
    a=p.parse_args()
    for s in a.sizes: dimensions(s)
    if min(a.repeats,a.threads)<1 or len(set(a.sizes))!=len(a.sizes) or len(set(a.seeds))!=len(a.seeds):
        p.error('Invalid settings')
    if (a.resume or a.status) and not a.output_dir: p.error('--output-dir required')
    methods=METHODS[:5] if a.no_rollout else METHODS
    settings=dict(sizes=a.sizes,seeds=a.seeds,repeats=a.repeats,threads=a.threads,methods=methods,
                  reference_csv=str(a.reference_csv.resolve()) if a.reference_csv else None)
    out=(a.output_dir or ROOT/'results/generalization/production_structures'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    expected=[]
    for size in a.sizes:
        for seed in a.seeds:
            for rep in range(1,a.repeats+1):
                shift=(rep-1)%len(methods)
                expected.extend((size,seed,rep,m) for m in methods[shift:]+methods[:shift])
    path=out/'benchmark.csv'; rows=[]
    if a.resume or a.status:
        old=json.loads((out/'config.json').read_text())
        if old['settings']!=settings: raise RuntimeError('Settings mismatch')
        if path.exists():
            with path.open(newline='') as f: rows=list(csv.DictReader(f))
    done={key(r):r for r in rows}
    if len(done)!=len(rows) or not set(done).issubset(expected): raise RuntimeError('Invalid checkpoint')
    print(f'Results: {out}\nSaved: {len(done)}/{len(expected)}',flush=True)
    if a.status:
        print('Next:',next((k for k in expected if k not in done),'COMPLETE')); return
    import torch
    from jssp_gnn.modules.graph_matrix import SB3LikeActorMatrix
    from jssp_gnn.utils.tensor_ops import concat_node_graph_features
    from jssp_gnn.solver import GnnMatrixSolver
    from jssp_core.instances.jssp import generate_random_jssp_instance, validate_instance, get_ft06_instance
    from jssp_core.solver.heuristics import job_heuristic_factory, heuristic_rng
    spec=importlib.util.spec_from_file_location('rollout_module',BASE)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.torch=torch; mod.SB3LikeActorMatrix=SB3LikeActorMatrix; mod.concat_node_graph_features=concat_node_graph_features
    sources=[Path(__file__).resolve(),BASE,PACKAGE]
    if a.reference_csv: sources.append(a.reference_csv.resolve())
    hashes={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in sources}
    if a.resume:
        if hashes!=old['hashes']: raise RuntimeError('Source, reference or model changed')
    else:
        out.mkdir(parents=True,exist_ok=False)
        (out/'config.json').write_text(json.dumps(dict(settings=settings,hashes=hashes),indent=2))
    refs={}
    if a.reference_csv:
        with a.reference_csv.open(newline='') as f:
            for r in csv.DictReader(f):
                k=(r['size'],int(r['seed']))
                if k in refs and refs[k]!=r['instance_hash']: raise RuntimeError('Conflicting reference hashes')
                refs[k]=r['instance_hash']
    torch.set_num_threads(a.threads); torch.set_num_interop_threads(1); torch.manual_seed(42)
    solver=GnnMatrixSolver.from_package(str(PACKAGE),device='cpu')
    mod.rollout(solver,get_ft06_instance(),'gnn_unrestricted')
    for size in a.sizes:
        jobs,machines=dimensions(size)
        for seed in a.seeds:
            random.seed(seed)
            instance=generate_random_jssp_instance(jobs,machines,1,99)
            valid,issues=validate_instance(instance)
            if not valid: raise RuntimeError(str(issues))
            ih=instance.get_hash(); lb=instance.get_lower_bound()
            ref=refs.get((size,seed))
            if ref is not None and ref!=ih: raise RuntimeError(f'Reference mismatch: {size}, {seed}')
            if any(r['instance_hash']!=ih for r in rows if key(r)[:2]==(size,seed)): raise RuntimeError('Instance mismatch')
            durations=[v for job in instance for _,v in job]
            workloads=[sum(v for job in instance for m,v in job if m==i) for i in range(machines)]
            instance_dir=out/'instances'; instance_dir.mkdir(exist_ok=True)
            (instance_dir/f'{size}_{seed}.json').write_text(json.dumps(instance))
            for k in expected:
                if k[:2]!=(size,seed) or k in done: continue
                _,_,rep,method=k
                data=deepcopy(instance); seq=plan=loop=calls=overrides=''
                print(f'Running {size} seed={seed} r={rep} {method}',flush=True)
                start=perf_counter()
                if method in METHODS[3:]:
                    result=mod.rollout(solver,data,method)
                    runtime=(perf_counter()-start)*1000
                    c=result['makespan']; loop=result['runtime_ms']; calls=result['rollout_calls']; overrides=result['overrides']
                    seq=mod.digest(result['sequence']); plan=mod.digest(sorted((j,o,t) for (j,o),t in result['schedule'].items()))
                else:
                    heuristic_rng.seed(seed)
                    schedule=job_heuristic_factory(method).solve(data)
                    runtime=(perf_counter()-start)*1000
                    ok,violations=schedule.validate_schedule()
                    if not ok or not schedule.is_complete(): raise RuntimeError(str(violations))
                    c=schedule.get_makespan(); plan=mod.digest(sorted((j,o,t) for (j,o),t in schedule.scheduled.items()))
                if not math.isfinite(c) or c<lb: raise RuntimeError('Invalid makespan')
                row=dict(size=size,seed=seed,repeat=rep,method=method,instance_hash=ih,reference_hash_match=ih==ref if ref is not None else '',
                         jobs=jobs,machines=machines,operations=jobs*machines,job_machine_ratio=jobs/machines,
                         graph_nodes=jobs*machines+machines,graph_edges=jobs*(machines-1)+2*jobs*machines,
                         total_work=sum(durations),duration_mean=mean(durations),duration_cv=pstdev(durations)/mean(durations),
                         machine_workload_cv=pstdev(workloads)/mean(workloads),lower_bound=lb,makespan=c,
                         lower_bound_gap_percent=100*(c/lb-1),runtime_ms=runtime,solver_loop_ms=loop,
                         rollout_calls=calls,rollout_overrides=overrides,valid=True,complete=True,status='FEASIBLE',sequence_hash=seq,schedule_hash=plan)
                rows.append(row); done[k]=row
                mod.atomic_csv(path,rows); summarize(rows,out,mod.atomic_csv,a.repeats,methods)
                print(f'SAVED {len(done)}/{len(expected)} Cmax={c} ms={runtime:.3f}',flush=True)
    print(f'Finished: {out}',flush=True)


if __name__=='__main__':
    main()
