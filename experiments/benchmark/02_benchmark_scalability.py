"""Paired random JSSP benchmark with atomic per-run checkpoints."""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import random
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
SIZES = ['6x6', '10x10', '15x15', '20x20', '30x20', '50x50']
HEURISTICS = ['spt', 'mwr', 'mor', 'est', 'fddmwr', 'random',
              'nondelay_spt', 'nondelay_mwr', 'nondelay_fddmwr']


def atomic_csv(path, rows):
    if not rows:
        return
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def key(row):
    return (row['size'], int(row['seed']), int(row['repeat']), row['method'])


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':')).encode()).hexdigest()


def summarize(rows, out):
    groups = {}
    for r in rows:
        groups.setdefault((r['size'], int(r['seed']), r['method']), []).append(r)
    summary = []
    for (size, seed, method), group in groups.items():
        good = [r for r in group if str(r['valid']) == 'True' and str(r['complete']) == 'True' and r['makespan'] not in ('', None)]
        summary.append(dict(size=size, seed=seed, method=method, runs=len(group), feasible_runs=len(good),
                            optimal_proofs=sum(r['status']=='OPTIMAL' for r in good),
                            median_runtime_ms=median(float(r['runtime_ms']) for r in group),
                            median_makespan=median(float(r['makespan']) for r in good) if good else '',
                            median_lb_gap_percent=median(float(r['lower_bound_gap_percent']) for r in good) if good else ''))
    atomic_csv(out / 'summary.csv', summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sizes', nargs='+', choices=SIZES, default=SIZES)
    p.add_argument('--seeds', nargs='+', type=int, default=[42,43,44,45,46])
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--cp-workers', type=int, default=1)
    p.add_argument('--cp-limits', nargs='+', type=int, default=[1,5])
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--status', action='store_true')
    p.add_argument('--reference-csv', type=Path, default=ROOT/'results/jssp_core/scalability_benchmark.csv')
    a = p.parse_args()
    if min(a.repeats,a.threads,a.cp_workers,*a.cp_limits)<1:
        p.error('Positive settings required')
    if any(len(set(v))!=len(v) for v in (a.sizes,a.seeds,a.cp_limits)):
        p.error('Duplicate settings')
    if (a.resume or a.status) and not a.output_dir:
        p.error('--output-dir required')
    out = (a.output_dir or ROOT/'results/benchmark/scalability'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    methods = HEURISTICS + [f'cp_sat_{t}s' for t in a.cp_limits] + ['gnn_original','gnn_optimized']
    config = dict(sizes=a.sizes,seeds=a.seeds,repeats=a.repeats,threads=a.threads,cp_workers=a.cp_workers,cp_limits=a.cp_limits)
    expected=[]
    for size in a.sizes:
        for seed in a.seeds:
            for rep in range(1,a.repeats+1):
                shift=(rep-1)%len(methods)
                expected.extend((size,seed,rep,m) for m in methods[shift:]+methods[:shift])
    path=out/'benchmark.csv'
    rows=[]
    if a.resume or a.status:
        old=json.loads((out/'config.json').read_text())
        if old['settings']!=config:
            p.error('Resume settings differ from saved configuration')
        if path.exists():
            with path.open(newline='') as f: rows=list(csv.DictReader(f))
    done={key(r):r for r in rows}
    if len(done)!=len(rows) or not set(done).issubset(expected):
        raise RuntimeError('Invalid checkpoint keys')
    print(f'Results: {out}\nSaved: {len(done)}/{len(expected)}',flush=True)
    if a.status:
        print('Next:',next((k for k in expected if k not in done),'COMPLETE'))
        return
    import torch
    from jssp_core.instances.jssp import generate_random_jssp_instance, validate_instance, get_ft06_instance
    from jssp_core.solver.heuristics import job_heuristic_factory, heuristic_rng
    from jssp_gnn.solver import GnnMatrixSolver
    base_path=ROOT/'experiments/benchmark/01_benchmark_standard_instances.py'
    cache_path=ROOT/'experiments/gnn/11_cached_graph_inference.py'
    base=load_module(base_path,'standard_benchmark')
    cached=base.load_cache_module()
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (base_path,cache_path,base.PACKAGE,Path(__file__).resolve())}
    if a.resume:
        if old['hashes']!=hashes: raise RuntimeError('Code or model changed since checkpoint')
    else:
        out.mkdir(parents=True,exist_ok=False)
        (out/'config.json').write_text(json.dumps(dict(settings=config,hashes=hashes),indent=2))
    reference={}
    if a.reference_csv.is_file():
        with a.reference_csv.open(newline='') as f:
            for r in csv.DictReader(f):
                reference[(f"{r['num_jobs']}x{r['num_machines']}",int(r['seed']))]=r['instance_hash']
    else:
        print('Module 04 reference CSV not found; hash comparison unavailable.',flush=True)
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    solver=GnnMatrixSolver.from_package(str(base.PACKAGE),device='cpu')
    for mode in ('original','combined_cache'):
        cached.rollout(solver,get_ft06_instance(),mode)
    for size in a.sizes:
        jobs,machines=map(int,size.split('x'))
        for seed in a.seeds:
            if all(k in done for k in expected if k[:2]==(size,seed)):
                continue
            random.seed(seed)
            instance=generate_random_jssp_instance(jobs,machines,1,99)
            valid,issues=validate_instance(instance)
            if not valid: raise RuntimeError(issues)
            ih=instance.get_hash()
            ref=reference.get((size,seed))
            if ref and ref!=ih: raise RuntimeError(f'Module 04 hash mismatch: {size} {seed}')
            if any(r['instance_hash']!=ih for r in rows if key(r)[:2]==(size,seed)):
                raise RuntimeError('Checkpoint instance mismatch')
            lb=instance.get_lower_bound()
            work=sum(p for job in instance for _,p in job)
            for k in (k for k in expected if k[:2]==(size,seed)):
                if k in done: continue
                _,_,rep,method=k
                print(f'Running {size} seed={seed} r={rep}/{a.repeats} {method}',flush=True)
                data=deepcopy(instance)
                status='ERROR'; bound=wall=loop=ms=None; complete=valid=False; error=''; seq_hash=plan_hash=''
                start=perf_counter()
                try:
                    if method.startswith('gnn_'):
                        result=cached.rollout(solver,data,'original' if method=='gnn_original' else 'combined_cache')
                        ms=result['makespan']; loop=result['runtime_ms']; complete=valid=True; status='FEASIBLE'
                        runtime=(perf_counter()-start)*1000
                        seq_hash=fingerprint(result['sequence'])
                        plan_hash=fingerprint(sorted((j,o,t) for (j,o),t in result['schedule'].items()))
                    else:
                        if method.startswith('cp_sat_'):
                            schedule,status,bound,wall=base.run_cp(data,int(method[7:-1]),seed,a.cp_workers)
                        else:
                            heuristic_rng.seed(seed)
                            schedule=job_heuristic_factory(method).solve(data)
                            status='FEASIBLE'
                        runtime=(perf_counter()-start)*1000
                        if schedule is not None:
                            complete=schedule.is_complete(); valid,violations=schedule.validate_schedule()
                            ms=schedule.get_makespan(); error='' if valid else str(violations)
                    if complete and valid and ms<lb: raise RuntimeError('Makespan below lower bound')
                except Exception as exc:
                    runtime=(perf_counter()-start)*1000; status='ERROR'; valid=False; error=repr(exc)
                good=complete and valid and status in ('FEASIBLE','OPTIMAL')
                row=dict(size=size,seed=seed,repeat=rep,method=method,instance_hash=ih,module04_hash_match=(ref==ih if ref else ''),jobs=jobs,machines=machines,operations=jobs*machines,lower_bound=lb,makespan=ms if good else '',lower_bound_gap_percent=100*(ms/lb-1) if good else '',utilization_percent=100*work/(machines*ms) if good else '',runtime_ms=runtime,gnn_loop_ms=loop,cp_bound=bound,cp_wall_seconds=wall,status=status,complete=complete,valid=valid,error=error,sequence_hash=seq_hash,schedule_hash=plan_hash)
                rows.append(row); done[k]=row
                atomic_csv(path,rows); summarize(rows,out)
                print(f'SAVED {len(done)}/{len(expected)} {status} Cmax={row["makespan"]} ms={runtime:.3f}',flush=True)
                other=done.get((size,seed,rep,'gnn_original' if method=='gnn_optimized' else 'gnn_optimized')) if method.startswith('gnn_') else None
                if other and seq_hash and other['sequence_hash'] and (seq_hash!=other['sequence_hash'] or plan_hash!=other['schedule_hash']):
                    print('WARNING: GNN equivalence failed',flush=True)
    print(f'Finished: {out}',flush=True)


if __name__=='__main__':
    main()

