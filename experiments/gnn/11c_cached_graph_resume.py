import argparse
import hashlib
import json
import os
import csv
import random
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from jssp_core.instances.jssp import generate_random_jssp_instance, get_ft06_instance
from jssp_gnn.solver import GnnMatrixSolver
from jssp_gnn.modules.graph_matrix import SB3LikeActorMatrix
from jssp_gnn.utils.tensor_ops import concat_node_graph_features
from torchrl.envs.utils import ExplorationType, set_exploration_type

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'external/unified-graph-rl-jssp/examples/20x20_model.tar.gz'
RESULTS = ROOT / 'results/gnn/cached_graph_scalability'
MODES = ('original', 'lightweight_candidate', 'cached_edge', 'cached_machine', 'combined_cache')


def direct_action(actor, x, edges, mask, candidate, skip):
    ids = torch.where(mask)[0]
    if not ids.numel():
        raise RuntimeError('No valid actions')
    if skip and ids.numel() == 1:
        return ids[0], None, True
    if not candidate:
        logits = actor(x, edges, mask)
        return logits.masked_fill(~mask, float('-inf')).argmax(), logits[mask], False
    h, g, _ = actor.shared_extractor(x, edges)
    ops = h[:mask.numel()][ids]
    logits = actor.policy_head(concat_node_graph_features(ops, g)).squeeze(-1)
    return ids[logits.argmax()], logits, False


def rollout(solver, instance, mode, check=False, reference=None):
    env = solver._create_not_random_env(instance)
    try:
        solver._load_model(env)
        policy = solver.policy_module
        policy.eval()
        actor = next(m for m in policy.modules() if isinstance(m, SB3LikeActorMatrix))
        if actor.forward_type != 'operation':
            raise RuntimeError('Operation-level policy required')
        light = mode != 'original'
        candidate = light
        skip = False
        cache_edge = mode in ('cached_edge', 'combined_cache')
        cache_machine = mode in ('cached_machine', 'combined_cache')
        seq, states = [], []
        max_error, skipped = 0.0, 0
        n = sum(map(len, instance))
        with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
            td = env.reset()
            core = env.base_env.env
            schedule = core.schedule
            provider = core.observation_provider
            
            x, edges, mask = td['observation','node_feats'], td['observation','edge_index'], td['mask']
            start = perf_counter()
            
            
            cache_start = perf_counter()
            if cache_edge or cache_machine:
                if provider.name != 'lb_bipartite_non_overlapping_gnn':
                    raise RuntimeError('Unsupported observation provider for static caching')
            if cache_edge:
                
                cached_edges = edges
            if cache_machine:
                
                mapping = [[] for _ in range(schedule.num_machines)]
                for j, job_ops in enumerate(schedule.instance):
                    for o, (m, _) in enumerate(job_ops):
                        mapping[m].append((j, o))
                if check:
                    for m, ops in enumerate(mapping):
                        if ops != schedule.get_operations_on_machine(m):
                            raise RuntimeError('Machine mapping mismatch')

                def cached_operations(machine_id):
                    if not 0 <= machine_id < len(mapping):
                        raise ValueError('Invalid machine ID')
                    return mapping[machine_id]

                
                
                schedule.get_operations_on_machine = cached_operations
            setup_ms = (perf_counter()-cache_start)*1000
            while len(seq) < n:
                if not light:
                    if td['done'].item():
                        raise RuntimeError('Premature termination')
                    x, edges, mask = td['observation','node_feats'], td['observation','edge_index'], td['mask']
                if mode == 'original':
                    td = policy(td)
                    action = td['action']
                    logits = td['logits'][mask] if check else None
                    did_skip = False
                else:
                    action, logits, did_skip = direct_action(actor, x, edges, mask, candidate, skip)
                a = int(action.item())
                if not mask[a].item():
                    raise RuntimeError('Illegal action')
                if check:
                    if reference is None:
                        states.append((x.clone(), edges.clone(), mask.clone(), logits.clone(), a))
                    else:
                        rx, re, rm, rl, ra = reference[len(seq)]
                        if not (torch.equal(x, rx) and torch.equal(edges, re) and torch.equal(mask, rm)):
                            raise RuntimeError(f'Observation mismatch at step {len(seq)+1}')
                        if logits is not None:
                            max_error = max(max_error, (logits-rl).abs().max().item())
                            torch.testing.assert_close(logits, rl, atol=1e-5, rtol=1e-5)
                        elif mask.sum().item() != 1:
                            raise RuntimeError('Unsafe skip')
                        if a != ra:
                            raise RuntimeError(f'Action mismatch at step {len(seq)+1}')
                seq.append(a)
                skipped += int(did_skip)
                if light:
                    job, op = schedule.flat_index_to_job_op(a)
                    if schedule.job_next_op[job] != op or not schedule.schedule_job(job):
                        raise RuntimeError('Invalid schedule transition')
                    
                    
                    if cache_edge:
                        x = torch.from_numpy(provider._build_node_features(schedule))
                        edges = cached_edges
                    else:
                        obs = provider.get_observation(schedule)
                        x = torch.from_numpy(obs['node_feats'])
                        edges = torch.from_numpy(obs['edge_index'])
                    mask = torch.from_numpy(schedule.get_valid_operation_mask())
                else:
                    td['action'] = action
                    td = env.step(td)['next']
            elapsed = (perf_counter()-start)*1000
            if not light and (not td['done'].item() or td['truncated'].item()):
                raise RuntimeError('Unexpected termination status')
            if check and reference is not None and len(reference) != len(seq):
                raise RuntimeError('Reference length mismatch')
        valid, violations = schedule.validate_schedule()
        if not valid or not schedule.is_complete():
            raise RuntimeError(f'Invalid schedule: {violations}')
        return dict(runtime_ms=elapsed, cache_setup_ms=setup_ms, sequence=seq, schedule=dict(schedule.scheduled),
                    makespan=schedule.get_makespan(), max_logit_error=max_error,
                    skipped_steps=skipped, states=states)
    finally:
        env.close()


def atomic_write(path, write):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_json(path, data):
    atomic_write(path, lambda f: json.dump(data, f, indent=2))


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_rows(path):
    if not path.exists():
        return []
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def save_rows(path, rows):
    if not rows:
        return
    def write(f):
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_write(path, write)


def key(row):
    return (row['size'], int(row['seed']), int(row['threads']),
            int(row['repeat']), row['mode'])


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def file_digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def plan_dict(plan):
    return [[int(j), int(o), float(t)] for (j, o), t in sorted(plan.items())]


def summarize(rows, summaries, size, seed, threads, repeats):
    subset = [r for r in rows if r['size'] == size and int(r['seed']) == seed
              and int(r['threads']) == threads]
    groups = {m: [r for r in subset if r['mode'] == m] for m in MODES}
    if any(len(g) != repeats for g in groups.values()):
        return summaries
    times = {m: median(float(r['runtime_ms']) for r in g) for m, g in groups.items()}
    base, light = times['original'], times['lightweight_candidate']
    summaries = [r for r in summaries if not (r['size'] == size and int(r['seed']) == seed
                 and int(r['threads']) == threads)]
    for m, g in groups.items():
        ms = times[m]
        if len({float(r['makespan']) for r in g}) != 1:
            raise RuntimeError('Inconsistent makespan')
        summaries.append(dict(size=size, seed=seed, threads=threads, mode=m,
            median_ms=ms, speedup=base/ms, reduction_percent=100*(1-ms/base),
            cache_setup_ms=median(float(r['cache_setup_ms']) for r in g),
            speedup_vs_lightweight=light/ms, makespan=float(g[0]['makespan']),
            sequence_match=True, schedule_match=True, observation_match=True,
            max_logit_error=max(float(r['max_logit_error']) for r in g),
            skipped_steps=int(g[0]['skipped_steps'])))
        print(f'{size} seed={seed} {m:28s} {ms:10.3f} ms  {base/ms:.3f}x', flush=True)
    return summaries


def main():
    parser = argparse.ArgumentParser(description='Checkpointed caching benchmark')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--sizes', nargs='+', default=['30x20', '50x50'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[42])
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--status', action='store_true')
    args = parser.parse_args()
    folder = (ROOT / args.output_dir).resolve()
    if not folder.is_dir():
        parser.error('Choose the existing interrupted run directory')
    if args.repeats < 1 or args.threads < 1:
        parser.error('Positive repeats and threads required')
    if len(set(args.sizes)) != len(args.sizes) or len(set(args.seeds)) != len(args.seeds):
        parser.error('Duplicate sizes or seeds')
    legacy = folder / f'benchmark_threads_{args.threads}.csv'
    checkpoint = folder / f'benchmark_resume_threads_{args.threads}.csv'
    summary_path = folder / f'summary_resume_threads_{args.threads}.csv'
    config_path = folder / f'resume_config_threads_{args.threads}.json'
    rows = load_rows(checkpoint if checkpoint.exists() else legacy)
    done = {key(r) for r in rows}
    if len(done) != len(rows):
        raise RuntimeError('Duplicate checkpoint rows')
    for r in rows:
        if r['sequence_match'] != 'True' or r['schedule_match'] != 'True':
            raise RuntimeError('Invalid saved result')
        if not float(r['runtime_ms']) > 0:
            raise RuntimeError('Invalid saved timing')
    requested = [(size, seed, args.threads, repeat+1, mode)
        for size in args.sizes for seed in args.seeds for repeat in range(args.repeats)
        for mode in MODES[repeat % len(MODES):] + MODES[:repeat % len(MODES)]]
    if any(k not in set(requested) for k in done):
        raise RuntimeError('Saved rows outside requested configuration; use original sizes/seeds/repeats')
    missing = [k for k in requested if k not in done]
    print(f'Directory: {folder}', flush=True)
    for size in args.sizes:
        for seed in args.seeds:
            count = sum(k[:3] == (size, seed, args.threads) for k in done)
            print(f'{size} seed={seed}: {count}/{args.repeats*len(MODES)} saved', flush=True)
    print(f'Next: {missing[0] if missing else "COMPLETE"}', flush=True)
    if args.status:
        return
    config = dict(sizes=args.sizes, seeds=args.seeds, threads=args.threads,
                  repeats=args.repeats, modes=list(MODES), package_sha256=file_digest(PACKAGE),
                  script_sha256=file_digest(Path(__file__)))
    if config_path.exists():
        if load_json(config_path) != config:
            raise RuntimeError('Resume configuration changed')
    else:
        if checkpoint.exists():
            raise RuntimeError('Checkpoint configuration missing')
        save_json(config_path, config)
    if rows and not checkpoint.exists():
        save_rows(checkpoint, rows)
    summaries = load_rows(summary_path if summary_path.exists() else
                          folder / f'summary_threads_{args.threads}.csv')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    solver = None
    try:
        for size in args.sizes:
            jobs, machines = map(int, size.lower().split('x'))
            for seed in args.seeds:
                pending = [k for k in requested if k[:3] == (size, seed, args.threads) and k not in done]
                if pending:
                    if solver is None:
                        solver = GnnMatrixSolver.from_package(str(PACKAGE), device='cpu')
                        for mode in MODES:
                            rollout(solver, get_ft06_instance(), mode)
                    random.seed(seed)
                    instance = generate_random_jssp_instance(jobs, machines, 1, 99)
                    signature = digest([list(job) for job in instance])
                    validation_path = folder / f'validation_{size}_{seed}_threads_{args.threads}.json'
                    if validation_path.exists():
                        ref = load_json(validation_path)
                        if ref['instance_sha256'] != signature or ref['config'] != config:
                            raise RuntimeError('Validation checkpoint mismatch')
                        print(f'Reusing validation: {size} seed={seed}', flush=True)
                    else:
                        print(f'Validating {size} seed={seed}', flush=True)
                        original = rollout(solver, instance, 'original', check=True)
                        errors = {'original': original['max_logit_error']}
                        for mode in MODES[1:]:
                            checked = rollout(solver, instance, mode, check=True, reference=original['states'])
                            if checked['schedule'] != original['schedule']:
                                raise RuntimeError('Schedule mismatch')
                            errors[mode] = checked['max_logit_error']
                        ref = dict(instance_sha256=signature, config=config, sequence=original['sequence'],
                                   schedule=plan_dict(original['schedule']), errors=errors)
                        save_json(validation_path, ref)
                        del original, checked
                    for _, _, _, repeat, mode in pending:
                        print(f'Running {size} seed={seed} repeat={repeat}/{args.repeats} mode={mode}', flush=True)
                        out = rollout(solver, instance, mode)
                        if out['sequence'] != ref['sequence'] or plan_dict(out['schedule']) != ref['schedule']:
                            raise RuntimeError('Timed rollout mismatch')
                        row = dict(size=size, seed=seed, threads=args.threads, mode=mode,
                            repeat=repeat, runtime_ms=out['runtime_ms'], cache_setup_ms=out['cache_setup_ms'],
                            makespan=out['makespan'], sequence_match=True, schedule_match=True,
                            skipped_steps=out['skipped_steps'], max_logit_error=ref['errors'][mode])
                        rows.append(row)
                        save_rows(checkpoint, rows)
                        done.add(key(row))
                        print(f'SAVED {size} repeat={repeat} mode={mode} runtime={out["runtime_ms"]:.3f} ms', flush=True)
                else:
                    print(f'SKIP completed {size} seed={seed}', flush=True)
                summaries = summarize(rows, summaries, size, seed, args.threads, args.repeats)
                save_rows(summary_path, summaries)
    except KeyboardInterrupt:
        print('Interrupted. Completed checkpoint rows are safe. Restart with the same command.', flush=True)
        raise SystemExit(130)
    print(f'Finished: {checkpoint}\nSummary: {summary_path}', flush=True)


if __name__ == '__main__':
    main()
