"""CPU benchmark for the pretrained operation-level GIN scheduling policy.

Run without arguments for a small benchmark; use --full for larger instances.
Each thread configuration runs in a fresh Python process.
"""
import argparse
import csv
import os
import random
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'external/unified-graph-rl-jssp/examples/20x20_model.tar.gz'
RESULTS = ROOT / 'results/gnn/inference_performance'


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def worker(args):
    import torch
    from jssp_core.instances.jssp import generate_random_jssp_instance, get_ft06_instance
    from jssp_gnn.solver import GnnMatrixSolver
    from jssp_gnn.modules.graph_matrix import SB3LikeActorMatrix
    from jssp_gnn.utils.tensor_ops import concat_node_graph_features
    from torchrl.envs.utils import ExplorationType, set_exploration_type

    if args.threads != 'default':
        torch.set_num_threads(int(args.threads))
        torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    sizes = [(6, 6), (10, 10), (15, 15), (20, 20), (30, 20), (50, 50)] if args.full else [(6, 6), (10, 10), (20, 20)]
    solver = GnnMatrixSolver.from_package(str(PACKAGE), device='cpu')
    rows, checks = [], []

    # Time a single callable on CPU; profiling is kept outside the benchmark.
    def timed(fn, totals, name):
        start = perf_counter()
        value = fn()
        totals[name] = totals.get(name, 0.0) + (perf_counter() - start) * 1000
        return value

    def rollout(instance, mode, profile=False, verify=False):
        env = solver._create_not_random_env(instance)
        solver._load_model(env)
        policy = solver.policy_module
        actor = next(m for m in policy.modules() if isinstance(m, SB3LikeActorMatrix))
        assert actor.forward_type == 'operation'
        extractor = actor.shared_extractor
        totals, seq = {}, []
        max_error = 0.0
        mismatch = 0
        evaluated = 0
        skipped = 0
        n = sum(map(len, instance))
        try:
            with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
                start = perf_counter()
                td = env.reset()
                reset_ms = (perf_counter() - start) * 1000
                start = perf_counter()
                while not td['done'].item():
                    if len(seq) >= n:
                        raise RuntimeError('Unexpected number of decisions')
                    mask = td['mask']
                    if not mask.any().item():
                        raise RuntimeError('No valid action')
                    if mode == 'original' and not profile:
                        td = policy(td)
                    else:
                        x = td['observation', 'node_feats']
                        e = td['observation', 'edge_index']
                        ids = torch.where(mask)[0]
                        if mode == 'candidate_skip' and ids.numel() == 1:
                            td['action'] = ids[0]
                            skipped += 1
                        else:
                            if profile:
                                h = x
                                for i, conv in enumerate(extractor.gnn.convs):
                                    h = timed(lambda: conv(h, e), totals, f'gin_{i+1}_ms')
                                g = timed(lambda: extractor.aggregate(h, batch=torch.zeros(h.size(0), dtype=torch.long, device=h.device)).squeeze(0), totals, 'pool_ms')
                            else:
                                h, g, _ = extractor(x, e)
                            def score():
                                ops = h[:mask.numel()]
                                if mode != 'original':
                                    ops = ops[ids]
                                return actor.policy_head(concat_node_graph_features(ops, g)).squeeze(-1)
                            logits = timed(score, totals, 'actor_ms') if profile else score()
                            evaluated += logits.numel()
                            def select():
                                if mode == 'original':
                                    return logits.masked_fill(~mask, float('-inf')).argmax()
                                return ids[logits.argmax()]
                            td['action'] = timed(select, totals, 'selection_ms') if profile else select()
                            if verify:
                                ref = actor(x, e, mask)
                                actual = logits[mask] if mode == 'original' else logits
                                max_error = max(max_error, (ref[mask] - actual).abs().max().item())
                                if not torch.allclose(ref[mask], actual, atol=1e-5, rtol=1e-5):
                                    raise RuntimeError('Candidate logits differ beyond tolerance')
                                mismatch += int(td['action'].item() != ref.masked_fill(~mask, float('-inf')).argmax().item())
                    action = int(td['action'].item())
                    if not mask[action].item():
                        raise RuntimeError('Invalid action')
                    seq.append(action)
                    if mode == 'original' and not profile:
                        evaluated += mask.numel()
                    transition = timed(lambda: env.step(td), totals, 'environment_ms') if profile else env.step(td)
                    td = transition['next']
                elapsed = (perf_counter() - start) * 1000
            schedule = env.env.schedule
            valid, violations = schedule.validate_schedule()
            if not valid or not schedule.is_complete() or len(seq) != n:
                raise RuntimeError(f'Invalid or incomplete schedule: {violations}')
            return dict(runtime_ms=elapsed, reset_ms=reset_ms, makespan=schedule.get_makespan(), sequence=seq, schedule=dict(schedule.scheduled), evaluated=evaluated, skipped=skipped, max_error=max_error, mismatch=mismatch, **totals)
        finally:
            env.close()

    # Warm up the model before collecting measurements.
    rollout(get_ft06_instance(), 'original')
    for jobs, machines in sizes:
        for seed in args.seeds:
            random.seed(seed)
            instance = generate_random_jssp_instance(jobs, machines, 1, 99)
            label = f'{jobs}x{machines}'
            reference = rollout(instance, 'original')
            for mode in ('original', 'candidate', 'candidate_skip'):
                # Check every visited state separately from timed trials.
                check = rollout(instance, mode, profile=True, verify=True)
                same_seq = check['sequence'] == reference['sequence']
                same_schedule = check['schedule'] == reference['schedule']
                checks.append(dict(size=label, seed=seed, mode=mode, threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(), sequence_match=same_seq, schedule_match=same_schedule, max_logit_error=check['max_error'], local_action_mismatches=check['mismatch'], makespan=check['makespan'], evaluated_logits=check['evaluated'], skipped_steps=check['skipped'], gin_1_ms=check.get('gin_1_ms',0), gin_2_ms=check.get('gin_2_ms',0), pool_ms=check.get('pool_ms',0), actor_ms=check.get('actor_ms',0), selection_ms=check.get('selection_ms',0), environment_ms=check.get('environment_ms',0)))
                for repeat in range(args.repeats):
                    result = rollout(instance, mode)
                    rows.append(dict(size=label, seed=seed, mode=mode, repeat=repeat+1, threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(), operations=jobs*machines, makespan=result['makespan'], lower_bound_gap_percent=100*(result['makespan']/instance.get_lower_bound()-1), runtime_ms=result['runtime_ms'], reset_ms=result['reset_ms'], ms_per_operation=result['runtime_ms']/(jobs*machines), sequence_match=result['sequence']==reference['sequence'], schedule_match=result['schedule']==reference['schedule'], evaluated_logits=result['evaluated'], skipped_steps=result['skipped']))
                print(f'{label} seed={seed} threads={args.threads} {mode}: median={median(r["runtime_ms"] for r in rows[-args.repeats:]):.3f} ms, sequence_match={same_seq}', flush=True)
            # Persist results incrementally in case a large instance is interrupted.
            write_csv(RESULTS / f'benchmark_{args.threads}.csv', rows)
            write_csv(RESULTS / f'profile_{args.threads}.csv', checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--threads', default='1,2,4,8,16,default')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.worker:
        worker(args)
        return
    configs = args.threads.split(',')
    all_rows = []
    for threads in configs:
        if threads != 'default' and (not threads.isdigit() or int(threads) < 1):
            parser.error('Invalid thread configuration')
        command = [sys.executable, str(Path(__file__).resolve()), '--worker', '--threads', threads, '--repeats', str(args.repeats), '--seeds', *map(str,args.seeds)]
        if args.full:
            command.append('--full')
        subprocess.run(command, check=True)
        with (RESULTS / f'benchmark_{threads}.csv').open(newline='', encoding='utf-8') as f:
            all_rows.extend(dict(r, thread_config=threads) for r in csv.DictReader(f))
    write_csv(RESULTS / 'benchmark_all.csv', all_rows)
    groups = {}
    for r in all_rows:
        groups.setdefault((r['size'], r['seed'], r['thread_config'], r['mode']), []).append(r)
    summary = []
    for (size, seed, threads, mode), records in groups.items():
        base = groups[(size, seed, threads, 'original')]
        baseline_ms = median(float(r['runtime_ms']) for r in base)
        ms = median(float(r['runtime_ms']) for r in records)
        summary.append(dict(size=size, seed=seed, thread_config=threads, mode=mode, median_ms=ms, speedup=baseline_ms/ms, makespan=records[0]['makespan'], all_sequences_match=all(r['sequence_match']=='True' for r in records), all_schedules_match=all(r['schedule_match']=='True' for r in records)))
    write_csv(RESULTS / 'benchmark_summary.csv', summary)
    print(f'\nResults saved to {RESULTS}')


if __name__ == '__main__':
    main()
