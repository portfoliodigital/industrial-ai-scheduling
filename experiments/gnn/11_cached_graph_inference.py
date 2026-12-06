"""Static graph caching benchmark for fixed deterministic JSSP.

Compare identical pretrained policies with and without per-instance caches.
Cache construction is included in runtime; model loading and reset are excluded.
No upstream source modifications, no retraining, no dynamic topology support.
"""
import argparse
import csv
import random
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
RESULTS = ROOT / 'results/gnn/cached_graph_inference'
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
            # Use identical initial observation, with no reset/setup in timing.
            x, edges, mask = td['observation','node_feats'], td['observation','edge_index'], td['mask']
            start = perf_counter()
            # Scope caches to this newly reset instance, never to the solver.
            # Keep original edge order, dtype and shape from upstream.
            cache_start = perf_counter()
            if cache_edge or cache_machine:
                if provider.name != 'lb_bipartite_non_overlapping_gnn':
                    raise RuntimeError('Unsupported observation provider for static caching')
            if cache_edge:
                # Reset has already built the exact edge tensor. Reuse it.
                cached_edges = edges
            if cache_machine:
                # Build the same ordered lists as the upstream full scan.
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

                # The upstream feature builder only reads these lists.
                # Patch this local Schedule instance, not its class or source.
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
                    # No reward, schedule copy, Gym step or TensorDict construction.
                    # Keep the original observation semantics, including final state.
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


def save(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--sizes', nargs='+', default=['6x6','10x10','20x20'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[42])
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1 or args.threads < 1:
        parser.error('Positive repeats and threads required')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    RESULTS.mkdir(parents=True, exist_ok=True)
    solver = GnnMatrixSolver.from_package(str(PACKAGE), device='cpu')
    for mode in MODES:
        rollout(solver, get_ft06_instance(), mode)
    rows, summary = [], []
    for size in args.sizes:
        jobs, machines = map(int, size.lower().split('x'))
        for seed in args.seeds:
            random.seed(seed)
            instance = generate_random_jssp_instance(jobs, machines, 1, 99)
            ref = rollout(solver, instance, 'original', check=True)
            checks = {'original': ref}
            for mode in MODES[1:]:
                checks[mode] = rollout(solver, instance, mode, check=True, reference=ref['states'])
                if checks[mode]['schedule'] != ref['schedule']:
                    raise RuntimeError(f'Schedule mismatch: {mode}')
            # Rotate test order to reduce systematic warm-up/thermal bias.
            for repeat in range(args.repeats):
                offset = repeat % len(MODES)
                for mode in MODES[offset:] + MODES[:offset]:
                    out = rollout(solver, instance, mode)
                    same_seq = out['sequence'] == ref['sequence']
                    same_plan = out['schedule'] == ref['schedule']
                    if not same_seq or not same_plan:
                        raise RuntimeError(f'Timed rollout mismatch: {mode}')
                    rows.append(dict(size=size, seed=seed, threads=args.threads, mode=mode,
                                     repeat=repeat+1, runtime_ms=out['runtime_ms'], cache_setup_ms=out['cache_setup_ms'], makespan=out['makespan'],
                                     sequence_match=same_seq, schedule_match=same_plan,
                                     skipped_steps=out['skipped_steps'], max_logit_error=checks[mode]['max_logit_error']))
            base = median(r['runtime_ms'] for r in rows if r['size']==size and r['seed']==seed and r['mode']=='original')
            for mode in MODES:
                subset = [r for r in rows if r['size']==size and r['seed']==seed and r['mode']==mode]
                ms = median(r['runtime_ms'] for r in subset)
                summary.append(dict(size=size, seed=seed, threads=args.threads, mode=mode,
                                    median_ms=ms, speedup=base/ms, reduction_percent=100*(1-ms/base),
                                    cache_setup_ms=median(r['cache_setup_ms'] for r in subset),
                                    speedup_vs_lightweight=median(r['runtime_ms'] for r in rows if r['size']==size and r['seed']==seed and r['mode']=='lightweight_candidate')/ms,
                                    makespan=ref['makespan'], sequence_match=True, schedule_match=True,
                                    observation_match=True, max_logit_error=checks[mode]['max_logit_error'],
                                    skipped_steps=checks[mode]['skipped_steps']))
                print(f'{size} seed={seed} {mode:28s} {ms:10.3f} ms  {base/ms:.3f}x  sequence_match=True')
            save(RESULTS / f'benchmark_threads_{args.threads}.csv', rows)
            save(RESULTS / f'summary_threads_{args.threads}.csv', summary)
    print(f'\nResults: {RESULTS}')


if __name__ == '__main__':
    main()
