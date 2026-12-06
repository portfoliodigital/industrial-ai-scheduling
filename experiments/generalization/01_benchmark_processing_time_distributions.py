"""Paired distribution-shift benchmark using the existing Module 06.5 solver."""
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
from statistics import mean, median, pstdev, NormalDist
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'experiments/benchmark/05_benchmark_rollout_gnn.py'
PACKAGE = ROOT / 'external/unified-graph-rl-jssp/examples/20x20_model.tar.gz'
DISTRIBUTIONS = ['uniform', 'normal', 'lognormal', 'bimodal']
METHODS = ['fddmwr', 'nondelay_mwr', 'nondelay_fddmwr', 'gnn_unrestricted', 'gnn_delta_0', 'gnn_nd_top3', 'mwr_nd_top3']


def transform(u, distribution):
    # Use common duration ranks to control the assignment of short and long operations.
    if distribution == 'normal':
        value = 50 + 20 * NormalDist().inv_cdf(u)
    elif distribution == 'lognormal':
        sigma = 0.6
        value = math.exp(math.log(50) - sigma**2 / 2 + sigma * NormalDist().inv_cdf(u))
    elif distribution == 'bimodal':
        value = (20 + 10 * NormalDist().inv_cdf(2*u)) if u < .5 else (80 + 10 * NormalDist().inv_cdf(max(0.005, 2*u-1)))
    else:
        raise ValueError(distribution)
    return max(1.0, value)


def matched_durations(raw, target):
    # Match the uniform instance's total workload exactly with positive integers.
    lo, hi = 0.0, max(1.0, target / min(raw))
    for _ in range(70):
        mid = (lo + hi) / 2
        if sum(max(1, x*mid) for x in raw) < target:
            lo = mid
        else:
            hi = mid
    values = [max(1, x*(lo+hi)/2) for x in raw]
    result = [math.floor(x) for x in values]
    remaining = target - sum(result)
    order = sorted(range(len(values)), key=lambda i: (-(values[i]-result[i]), i))
    assert 0 <= remaining <= len(result)
    for i in order[:remaining]:
        result[i] += 1
    assert sum(result) == target and min(result) >= 1
    return result


def shifted(base, distribution):
    if distribution == 'uniform':
        return deepcopy(base)
    durations = [p for job in base for _, p in job]
    # Mid-bin quantiles avoid endpoints and retain the original duration ordering approximately.
    raw = [transform((p-.5)/99, distribution) for p in durations]
    result = iter(matched_durations(raw, sum(durations)))
    return type(base)([[(m, next(result)) for m, _ in job] for job in base])


def key(r):
    return r['distribution'], int(r['seed']), int(r['repeat']), r['method']


def summarize(rows, out, save):
    groups = {}
    for r in rows:
        groups.setdefault((r['distribution'], int(r['seed']), r['method']), []).append(r)
    metrics = []
    for (d,s,m), g in groups.items():
        metrics.append(dict(distribution=d, seed=s, method=m, runs=len(g), makespan=median(float(r['makespan']) for r in g), runtime_ms=median(float(r['runtime_ms']) for r in g), lb_gap_percent=median(float(r['lower_bound_gap_percent']) for r in g)))
    save(out/'instance_metrics.csv', metrics)
    lookup = {(r['distribution'],r['seed'],r['method']):r for r in metrics}
    paired = []
    for d,s,m in lookup:
        needed = [(d,s,x) for x in METHODS]
        if not all(x in lookup for x in needed):
            continue
        r = lookup[d,s,m]
        best = min(lookup[d,s,x]['makespan'] for x in METHODS[:3])
        uniform = lookup.get(('uniform',s,m))
        paired.append(dict(distribution=d,seed=s,method=m,makespan=r['makespan'],runtime_ms=r['runtime_ms'],gap_vs_best_simple_percent=100*(r['makespan']/best-1),lb_gap_percent=r['lb_gap_percent'],lb_gap_change_vs_uniform_pp=r['lb_gap_percent']-uniform['lb_gap_percent'] if uniform else ''))
    save(out/'paired.csv',paired)
    summary=[]
    for d in DISTRIBUTIONS:
        for m in METHODS:
            g=[r for r in paired if r['distribution']==d and r['method']==m]
            if g:
                summary.append(dict(distribution=d,method=m,instances=len(g),mean_makespan=mean(r['makespan'] for r in g),mean_runtime_ms=mean(r['runtime_ms'] for r in g),mean_lb_gap_percent=mean(r['lb_gap_percent'] for r in g),mean_gap_vs_best_simple_percent=mean(r['gap_vs_best_simple_percent'] for r in g)))
    save(out/'summary.csv',summary)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--size',default='20x20')
    p.add_argument('--seeds',nargs='+',type=int,default=list(range(42,52)))
    p.add_argument('--distributions',nargs='+',choices=DISTRIBUTIONS,default=DISTRIBUTIONS)
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--status',action='store_true')
    a=p.parse_args()
    jobs,machines=map(int,a.size.split('x'))
    if min(jobs,machines,a.repeats,a.threads)<1 or len(set(a.seeds))!=len(a.seeds) or len(set(a.distributions))!=len(a.distributions):
        p.error('Invalid settings')
    if (a.resume or a.status) and not a.output_dir:
        p.error('--output-dir required')
    settings=dict(size=a.size,seeds=a.seeds,distributions=a.distributions,repeats=a.repeats,threads=a.threads,methods=METHODS)
    out=(a.output_dir or ROOT/'results/generalization/processing_time_distributions'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    expected=[]
    for s in a.seeds:
        for d in a.distributions:
            for r in range(1,a.repeats+1):
                shift=(r-1)%len(METHODS)
                expected.extend((d,s,r,m) for m in METHODS[shift:]+METHODS[:shift])
    path=out/'benchmark.csv'
    rows=[]
    if a.resume or a.status:
        old=json.loads((out/'config.json').read_text())
        if old['settings']!=settings: raise RuntimeError('Settings mismatch')
        if path.exists():
            with path.open(newline='') as f: rows=list(csv.DictReader(f))
    done={key(r):r for r in rows}
    if len(done)!=len(rows) or not set(done).issubset(expected): raise RuntimeError('Invalid checkpoint')
    print(f'Results: {out}\nSaved: {len(done)}/{len(expected)}',flush=True)
    if a.status:
        print('Next:',next((k for k in expected if k not in done),'COMPLETE'))
        return
    import torch
    from jssp_gnn.modules.graph_matrix import SB3LikeActorMatrix
    from jssp_gnn.utils.tensor_ops import concat_node_graph_features
    from jssp_gnn.solver import GnnMatrixSolver
    from jssp_core.instances.jssp import generate_random_jssp_instance, validate_instance, get_ft06_instance
    from jssp_core.solver.heuristics import job_heuristic_factory, heuristic_rng
    spec=importlib.util.spec_from_file_location('rollout_module',BASE)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.torch=torch; mod.SB3LikeActorMatrix=SB3LikeActorMatrix; mod.concat_node_graph_features=concat_node_graph_features
    hashes={str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in (Path(__file__).resolve(),BASE,PACKAGE)}
    if a.resume:
        if hashes!=old['hashes']: raise RuntimeError('Source or model changed')
    else:
        out.mkdir(parents=True,exist_ok=False)
        (out/'config.json').write_text(json.dumps(dict(settings=settings,hashes=hashes),indent=2))
    torch.set_num_threads(a.threads); torch.set_num_interop_threads(1); torch.manual_seed(42)
    solver=GnnMatrixSolver.from_package(str(PACKAGE),device='cpu')
    mod.rollout(solver,get_ft06_instance(),'gnn_unrestricted')
    for seed in a.seeds:
        random.seed(seed)
        base=generate_random_jssp_instance(jobs,machines,1,99)
        route_hash=mod.digest([[m for m,_ in job] for job in base])
        for d in a.distributions:
            instance=shifted(base,d)
            valid,issues=validate_instance(instance)
            if not valid: raise RuntimeError(str(issues))
            ih=instance.get_hash(); lb=instance.get_lower_bound()
            if any(r['instance_hash']!=ih for r in rows if key(r)[:2]==(d,seed)): raise RuntimeError('Instance mismatch')
            durations=[p for job in instance for _,p in job]
            workloads=[sum(p for job in instance for m,p in job if m==i) for i in range(machines)]
            # Keep each generated instance for exact reproduction.
            instance_dir=out/'instances'; instance_dir.mkdir(exist_ok=True)
            (instance_dir/f'{d}_{seed}.json').write_text(json.dumps(instance))
            for k in expected:
                if k[:2]!=(d,seed) or k in done: continue
                _,_,rep,method=k
                data=deepcopy(instance); seq=plan=loop=calls=overrides=''
                print(f'Running {d} {a.size} seed={seed} r={rep} {method}',flush=True)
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
                row=dict(size=a.size,distribution=d,seed=seed,repeat=rep,method=method,instance_hash=ih,uniform_instance_hash=base.get_hash(),route_hash=route_hash,total_work=sum(durations),duration_mean=mean(durations),duration_std=pstdev(durations),duration_cv=pstdev(durations)/mean(durations),duration_min=min(durations),duration_max=max(durations),machine_workload_cv=pstdev(workloads)/mean(workloads),lower_bound=lb,makespan=c,lower_bound_gap_percent=100*(c/lb-1),runtime_ms=runtime,solver_loop_ms=loop,rollout_calls=calls,rollout_overrides=overrides,valid=True,complete=True,status='FEASIBLE',sequence_hash=seq,schedule_hash=plan)
                rows.append(row); done[k]=row
                mod.atomic_csv(path,rows); summarize(rows,out,mod.atomic_csv)
                print(f'SAVED {len(done)}/{len(expected)} Cmax={c} ms={runtime:.3f}',flush=True)
    print(f'Finished: {out}',flush=True)


if __name__=='__main__':
    main()
