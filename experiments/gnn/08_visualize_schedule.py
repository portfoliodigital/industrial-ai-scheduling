"""Visualize GNN scheduling traces and optional inference benchmarks."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results/gnn')
    parser.add_argument('--output', type=Path, default=ROOT / 'figures/gnn')
    parser.add_argument('--no-animation', action='store_true')
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    def load(name):
        path = args.results / name
        if not path.exists():
            print(f'Skipped missing input: {path}')
            return None
        return pd.read_csv(path)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / name, dpi=180, bbox_inches='tight')
        plt.close(fig)
        print(f'Saved: {out / name}')

    trace = load('ft06_gnn_decision_trace.csv')
    candidates = load('ft06_gnn_candidate_scores.csv')
    schedule = load('ft06_gnn_schedule.csv')
    if trace is not None:
        trace = trace.sort_values('step').reset_index(drop=True)
        if trace['step'].tolist() != list(range(1, len(trace) + 1)):
            raise ValueError('Decision steps must be consecutive')
        planned = trace.rename(columns={'machine_id': 'machine'})
    else:
        planned = schedule
    if planned is not None and not planned.empty:
        if planned.duplicated(['job_id', 'op_id']).any():
            raise ValueError('Duplicate operations in schedule')
        end = float(planned['end_time'].max())
        machines = sorted(planned['machine'].unique())
        jobs = sorted(planned['job_id'].unique())
        colors = {j: plt.get_cmap('tab10')(i % 10) for i, j in enumerate(jobs)}

        def draw(ax, rows, title):
            ax.clear()
            for r in rows.itertuples():
                ax.barh(r.machine, r.duration, left=r.start_time,
                        color=colors[r.job_id], edgecolor='white', height=.75)
                if r.duration >= end / 18:
                    ax.text(r.start_time + r.duration / 2, r.machine,
                            f'J{r.job_id}O{r.op_id}', ha='center', va='center', fontsize=7)
            ax.set(xlim=(0, end * 1.04), yticks=machines,
                   ylim=(max(machines)+.65, min(machines)-.65),
                   xlabel='Production time', ylabel='Machine', title=title)
            ax.grid(axis='x', alpha=.2)
            ax.legend(handles=[Patch(color=colors[j], label=f'J{j}') for j in jobs],
                      loc='upper center', bbox_to_anchor=(.5, -.15), ncol=min(6, len(jobs)))

        fig, ax = plt.subplots(figsize=(12, 5))
        draw(ax, planned, f'FT06 GNN schedule | Makespan = {end:g}')
        save(fig, 'ft06_gnn_gantt.png')
        if trace is not None and not args.no_animation:
            fig, ax = plt.subplots(figsize=(12, 5))
            def frame(k):
                draw(ax, planned.iloc[:k], f'GNN decision {k}/{len(planned)}')
            anim = FuncAnimation(fig, frame, frames=range(len(planned)+1), repeat=False)
            fig.subplots_adjust(bottom=.22)
            anim.save(out / 'ft06_gnn_decisions.gif', writer=PillowWriter(fps=3))
            plt.close(fig)
            print('Saved decision animation')
        if end > 0:
            utilization = planned.groupby('machine')['duration'].sum() / end * 100
            fig, ax = plt.subplots(figsize=(8, 4))
            utilization.plot.bar(ax=ax)
            ax.set(ylabel='Utilization (%)', xlabel='Machine', ylim=(0, 100),
                   title='Machine utilization over planned makespan')
            save(fig, 'ft06_machine_utilization.png')

    if trace is not None and not trace.empty:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.step(trace.step, trace.num_valid_actions, where='pre')
        ax.set(xlabel='Decision step', ylabel='Valid actions', title='Candidate count')
        save(fig, 'ft06_candidate_count.png')
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.step([0, *trace.step], [trace.partial_makespan_before.iloc[0], *trace.partial_makespan_after], where='post')
        ax.set(xlabel='Decision step', ylabel='Partial makespan', title='Schedule construction')
        save(fig, 'ft06_partial_makespan.png')
        rates = [trace[f'matches_{r}'].astype(str).str.lower().eq('true').mean()*100 for r in ('spt','mwr','est')]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(['SPT','MWR','EST'], rates)
        ax.set(ylabel='Agreement (%)', ylim=(0,100), title='Local decision agreement on GNN states')
        save(fig, 'ft06_heuristic_agreement.png')

    if candidates is not None and not candidates.empty:
        matrix = candidates.pivot(index='action', columns='step', values='probability')
        matrix = matrix.reindex(index=range(36), columns=range(1,37))
        fig, ax = plt.subplots(figsize=(12, 8))
        im = ax.imshow(np.ma.masked_invalid(matrix.to_numpy()), aspect='auto',
                       interpolation='nearest', origin='lower', vmin=0, vmax=1)
        selected = candidates[candidates['selected'].astype(str).str.lower().eq('true')]
        ax.scatter(selected.step-1, selected.action, marker='o', facecolors='none', edgecolors='red', s=32, label='Selected')
        ax.set(xlabel='Decision step', ylabel='Action ID', title='Valid action probability (blank = masked)')
        ax.set_xticks(np.arange(0,36,5), np.arange(1,37,5))
        ax.legend(loc='upper left', bbox_to_anchor=(1.03,1.08))
        fig.colorbar(im, ax=ax, label='Probability')
        save(fig, 'ft06_action_probabilities.png')

    summary = load('inference_performance/benchmark_summary.csv')
    if summary is not None and not summary.empty:
        # Compare modes within each thread configuration, aggregating paired seed results.
        for threads, group in summary.groupby('thread_config'):
            sizes = sorted(group['size'].unique(), key=lambda s: np.prod([int(x) for x in s.split('x')]))
            fig, ax = plt.subplots(figsize=(9, 5))
            for mode, g in group.groupby('mode'):
                y = g.groupby('size').median_ms.median().reindex(sizes)
                ax.plot(sizes, y, marker='o', label=mode)
            ax.set(yscale='log', xlabel='Instance size', ylabel='Median runtime (ms)', title=f'Inference runtime | threads={threads}')
            ax.legend()
            save(fig, f'gnn_runtime_threads_{threads}.png')
            fig, ax = plt.subplots(figsize=(9, 5))
            for mode, g in group.groupby('mode'):
                ax.plot(sizes, g.groupby('size').speedup.median().reindex(sizes), marker='o', label=mode)
            ax.axhline(1, linestyle='--', alpha=.5)
            ax.set(xlabel='Instance size', ylabel='Paired median speedup', title=f'Speedup | threads={threads}')
            ax.legend()
            save(fig, f'gnn_speedup_threads_{threads}.png')
        for (size, mode), group in summary.groupby(['size','mode']):
            values = group.groupby('thread_config').median_ms.median()
            print(f'{size} {mode}: fastest measured thread configuration = {values.idxmin()}')
    for path in sorted((args.results / 'inference_performance').glob('profile_*.csv')):
        profile = pd.read_csv(path)
        cols = ['gin_1_ms','gin_2_ms','pool_ms','actor_ms','selection_ms','environment_ms']
        if profile.empty:
            continue
        values = profile.groupby(['size','mode'])[cols].median()
        fig, ax = plt.subplots(figsize=(12, 5))
        values.plot.bar(stacked=True, ax=ax)
        ax.set(ylabel='Measured component time (ms)', title=f'Instrumented profiling | {path.stem}')
        ax.legend(fontsize=8)
        save(fig, f'gnn_{path.stem}.png')
    print('Visualization completed. Missing inputs were skipped.')

if __name__ == '__main__':
    main()
