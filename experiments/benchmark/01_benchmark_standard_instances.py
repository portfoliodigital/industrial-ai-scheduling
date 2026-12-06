"""Compare standard JSSP solvers using identical upstream instances."""
import argparse
import csv
import importlib.util
import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from ortools.sat.python import cp_model
from jssp_core.instances.jssp import JSSPInstance, validate_instance
from jssp_core.solver.heuristics import job_heuristic_factory, heuristic_rng
from jssp_core.solver.optimal import JSSPOptimalSolver
from jssp_gnn.solver import GnnMatrixSolver

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / 'external/unified-graph-rl-jssp'
PACKAGE = UPSTREAM / 'examples/20x20_model.tar.gz'
OPTIMA = dict(ft06=55, ft10=930, ft20=1165, la01=666, la02=655,
              la03=597, la04=590, la05=593)
HEURISTICS = ('spt', 'mwr', 'mor', 'est', 'fddmwr', 'random',
              'nondelay_spt', 'nondelay_mwr', 'nondelay_fddmwr')


def load_cache_module():
    path = ROOT / 'experiments/gnn/11_cached_graph_inference.py'
    spec = importlib.util.spec_from_file_location('cached_graph', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_cp(instance, limit, seed, workers):
    # Use the upstream model builder, but expose CP-SAT settings and bound.
    optimizer = JSSPOptimalSolver()
    optimizer.set_instance(instance)
    horizon = sum(p for job in instance for _, p in job)
    model, starts, _ = optimizer._build_model(horizon)
    cp = cp_model.CpSolver()
    cp.parameters.max_time_in_seconds = limit
    cp.parameters.num_search_workers = workers
    cp.parameters.random_seed = seed
    status = cp.Solve(model)
    schedule = optimizer._extract_solution(cp, starts) if status in (
        cp_model.OPTIMAL, cp_model.FEASIBLE) else None
    return schedule, cp.StatusName(status), cp.BestObjectiveBound(), cp.WallTime()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instances', nargs='+', choices=list(OPTIMA), default=list(OPTIMA))
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--cp-workers', type=int, default=1)
    parser.add_argument('--cp-limits', nargs='+', type=int, default=[1, 5])
    args = parser.parse_args()
    if min(args.repeats, args.threads, args.cp_workers, *args.cp_limits) < 1:
        parser.error('Positive repeats, threads, workers and budgets required')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    cached = load_cache_module()
    solver = GnnMatrixSolver.from_package(str(PACKAGE), device='cpu')
    # Warm up both implementations before measuring.
    warm = JSSPInstance.from_file(str(UPSTREAM / 'jssp_instances/ft06'))
    for mode in ('original', 'combined_cache'):
        cached.rollout(solver, warm, mode)
    out = ROOT / 'results/benchmark/standard_instances' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'config.json').write_text(json.dumps(vars(args), indent=2), encoding='utf-8')
    print(f'Results: {out}', flush=True)
    rows = []
    for name in args.instances:
        instance = JSSPInstance.from_file(str(UPSTREAM / 'jssp_instances' / name))
        valid, issues = validate_instance(instance)
        if not valid:
            raise RuntimeError(f'{name}: {issues}')
        optimum = OPTIMA[name]
        work = sum(p for job in instance for _, p in job)
        methods = list(HEURISTICS) + [f'cp_sat_{t}s' for t in args.cp_limits] + ['gnn_original', 'gnn_optimized']
        for repeat in range(args.repeats):
            plans = {}
            offset = repeat % len(methods)
            for method in methods[offset:] + methods[:offset]:
                data = deepcopy(instance)
                status, bound, wall, loop, sequence, plan = 'ERROR', None, None, None, None, None
                makespan, complete, valid, error = None, False, False, ''
                start = perf_counter()
                try:
                    if method.startswith('gnn_'):
                        mode = 'original' if method == 'gnn_original' else 'combined_cache'
                        result = cached.rollout(solver, data, mode)
                        loop = result['runtime_ms']
                        sequence, plan = result['sequence'], result['schedule']
                        makespan = result['makespan']
                        # rollout checks complete and valid before returning.
                        complete = valid = True
                        status = 'FEASIBLE'
                        schedule = None
                    elif method.startswith('cp_sat_'):
                        limit = int(method.removeprefix('cp_sat_').removesuffix('s'))
                        schedule, status, bound, wall = run_cp(data, limit, args.seed, args.cp_workers)
                    else:
                        heuristic_rng.seed(args.seed)
                        schedule = job_heuristic_factory(method).solve(data)
                        status = 'FEASIBLE'
                    runtime = (perf_counter() - start) * 1000
                    if schedule is not None:
                        complete = schedule.is_complete()
                        valid, violations = schedule.validate_schedule()
                        error = str(violations) if not valid else ''
                        makespan = schedule.get_makespan()
                    if complete and valid and makespan < optimum:
                        raise RuntimeError('Makespan below reference optimum: investigate instance or reference')
                except Exception as exc:
                    runtime = (perf_counter() - start) * 1000
                    status, valid, error = 'ERROR', False, repr(exc)
                if sequence is not None and valid:
                    plans[method] = (sequence, plan)
                good = complete and valid and status in ('FEASIBLE', 'OPTIMAL')
                row = dict(instance=name, instance_hash=instance.get_hash(), jobs=len(instance),
                           machines=instance.num_machines(), operations=sum(map(len, instance)),
                           method=method, repeat=repeat+1, seed=args.seed, threads=args.threads,
                           cp_workers=args.cp_workers if method.startswith('cp_sat_') else None,
                           reference_optimum=optimum, lower_bound=instance.get_lower_bound(),
                           makespan=makespan if good else None,
                           optimum_gap_percent=100*(makespan/optimum-1) if good else None,
                           utilization_percent=100*work/(instance.num_machines()*makespan) if good else None,
                           runtime_ms=runtime, gnn_loop_ms=loop, cp_bound=bound, cp_wall_seconds=wall,
                           status=status, complete=complete, valid=valid, error=error,
                           gnn_sequence_match=None, gnn_schedule_match=None)
                rows.append(row)
                print(f'{name} r={repeat+1} {method:24s} {status:10s} Cmax={row["makespan"]} ms={runtime:.3f}', flush=True)
            if len(plans)==2:
                a,b = plans['gnn_original'], plans['gnn_optimized']
                for row in rows[-len(methods):]:
                    if row['method'].startswith('gnn_'):
                        row['gnn_sequence_match'] = a[0]==b[0]
                        row['gnn_schedule_match'] = a[1]==b[1]
                if a != b:
                    print(f'WARNING: GNN equivalence failed for {name}, repeat {repeat+1}', flush=True)
            save_csv(out / 'benchmark.csv', rows)
    summary=[]
    for name in args.instances:
        for method in dict.fromkeys(r['method'] for r in rows):
            group=[r for r in rows if r['instance']==name and r['method']==method]
            good=[r for r in group if r['valid'] and r['complete'] and r['makespan'] is not None]
            summary.append(dict(instance=name, method=method, runs=len(group), feasible_runs=len(good),
                optimal_proofs=sum(r['status']=='OPTIMAL' for r in good),
                median_runtime_ms=median(r['runtime_ms'] for r in group),
                best_makespan=min((r['makespan'] for r in good), default=None),
                median_makespan=median(r['makespan'] for r in good) if good else None,
                median_gap_percent=median(r['optimum_gap_percent'] for r in good) if good else None,
                median_gnn_loop_ms=median(r['gnn_loop_ms'] for r in good) if good and good[0]['gnn_loop_ms'] is not None else None))
    save_csv(out / 'summary.csv', summary)
    print(f'Finished: {out}', flush=True)


if __name__ == '__main__':
    main()
