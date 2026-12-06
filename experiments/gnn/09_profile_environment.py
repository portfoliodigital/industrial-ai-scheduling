"""Profile nested environment calls during deterministic GNN inference.

Inclusive timings overlap; exclusive timings subtract instrumented child calls.
Run in the upstream Python environment. No upstream files are modified.
"""
import argparse
import csv
import random
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import torch
from jssp_core.instances.jssp import generate_random_jssp_instance, get_ft06_instance
from jssp_gnn.solver import GnnMatrixSolver
from torchrl.envs.utils import ExplorationType, set_exploration_type

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'external/unified-graph-rl-jssp/examples/20x20_model.tar.gz'
RESULTS = ROOT / 'results/gnn/environment_profile'


class Timer:
    """Record nested inclusive and exclusive wall-clock times."""

    def __init__(self):
        self.stack = []
        self.stats = defaultdict(lambda: [0, 0, 0])

    def wrap(self, name, fn):
        def measured(*args, **kwargs):
            frame = [perf_counter_ns(), 0]
            self.stack.append(frame)
            try:
                return fn(*args, **kwargs)
            finally:
                elapsed = perf_counter_ns() - frame[0]
                self.stack.pop()
                values = self.stats[name]
                values[0] += 1
                values[1] += elapsed
                values[2] += elapsed - frame[1]
                if self.stack:
                    self.stack[-1][1] += elapsed
        return measured

    def instrument(self, stack, obj, method, label):
        # Patch the class, not the instance: Schedule.copy may inspect instance data.
        cls = type(obj)
        if not hasattr(cls, method):
            return
        stack.enter_context(patch.object(cls, method, self.wrap(label, getattr(cls, method))))


def rollout(solver, instance, instrument=False):
    env = solver._create_not_random_env(instance)
    timer = Timer()
    try:
        solver._load_model(env)
        policy = solver.policy_module
        policy.eval()
        seq = []
        n = sum(map(len, instance))
        with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
            td = env.reset()
            graph = env.base_env
            core = graph.env
            schedule = core.schedule
            provider = core.observation_provider
            with ExitStack() as stack:
                if instrument:
                    groups = [
                        (graph, 'graph', ['_step', '_convert_observation']),
                        (core, 'core', ['step', '_get_obs', '_get_info', '_calculate_reward', 'action_masks']),
                        (schedule, 'schedule', ['copy', 'schedule_job', 'get_earliest_start_time', 'get_operation_lower_bounds', 'get_operations_on_machine', 'get_valid_operation_mask', 'flat_index_to_job_op', 'get_makespan', 'is_complete']),
                        (provider, 'provider', ['get_observation', '_build_node_features', '_build_edge_index', '_build_edge_indices', '_normalize_by_all_operations']),
                    ]
                    for obj, prefix, methods in groups:
                        for method in methods:
                            timer.instrument(stack, obj, method, f'{prefix}.{method}')
                env_step = timer.wrap('torchrl.step', env.step) if instrument else env.step
                start = perf_counter_ns()
                while not td['done'].item():
                    if len(seq) >= n:
                        raise RuntimeError('Too many decisions')
                    td = policy(td)
                    action = int(td['action'].item())
                    if not td['mask'][action].item():
                        raise RuntimeError('Illegal action')
                    seq.append(action)
                    td = env_step(td)['next']
                elapsed = (perf_counter_ns() - start) / 1e6
        valid, violations = schedule.validate_schedule()
        if not valid or not schedule.is_complete() or len(seq) != n:
            raise RuntimeError(f'Invalid schedule: {violations}')
        return elapsed, seq, dict(schedule.scheduled), schedule.get_makespan(), timer.stats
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
    parser.add_argument('--sizes', nargs='+', default=['6x6', '10x10', '20x20'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[42])
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or args.threads < 1:
        parser.error('Positive repeats and threads required')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    RESULTS.mkdir(parents=True, exist_ok=True)
    solver = GnnMatrixSolver.from_package(str(PACKAGE), device='cpu')
    rollout(solver, get_ft06_instance())
    rows, summary = [], []
    for size in args.sizes:
        j, m = map(int, size.lower().split('x'))
        for seed in args.seeds:
            random.seed(seed)
            instance = generate_random_jssp_instance(j, m, 1, 99)
            baseline = [rollout(solver, instance) for _ in range(args.repeats)]
            profiles = []
            for repeat in range(1, args.repeats + 1):
                elapsed, seq, plan, makespan, stats = rollout(solver, instance, True)
                if seq != baseline[0][1] or plan != baseline[0][2]:
                    raise RuntimeError('Profiling changed the schedule')
                profiles.append(elapsed)
                env_ns = stats['torchrl.step'][1]
                for name, (calls, inc, exc) in stats.items():
                    rows.append(dict(size=size, seed=seed, repeat=repeat, threads=args.threads,
                                     component=name, calls=calls, inclusive_ms=inc/1e6,
                                     exclusive_ms=exc/1e6, exclusive_env_percent=100*exc/env_ns,
                                     inclusive_env_percent=100*inc/env_ns, makespan=makespan))
            base_ms = median(x[0] for x in baseline)
            prof_ms = median(profiles)
            summary.append(dict(size=size, seed=seed, threads=args.threads, baseline_ms=base_ms,
                                profiled_ms=prof_ms, instrumentation_ratio=prof_ms/base_ms,
                                makespan=baseline[0][3], sequence_match=True, schedule_match=True))
            current = [r for r in rows if r['size']==size and r['seed']==seed]
            print(f'\n{size} seed={seed}: baseline={base_ms:.3f} ms; profiled={prof_ms:.3f} ms')
            for name in sorted({r['component'] for r in current}, key=lambda name: -median(r['exclusive_ms'] for r in current if r['component']==name)):
                subset = [r for r in current if r['component']==name]
                print(f'{name:42s} exclusive={median(r["exclusive_ms"] for r in subset):9.3f} ms  share={median(r["exclusive_env_percent"] for r in subset):6.2f}%')
            save(RESULTS / f'components_threads_{args.threads}.csv', rows)
            save(RESULTS / f'summary_threads_{args.threads}.csv', summary)
    print(f'\nResults: {RESULTS}')


if __name__ == '__main__':
    main()
