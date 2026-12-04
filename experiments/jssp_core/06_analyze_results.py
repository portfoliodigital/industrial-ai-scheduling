"""Analyze scheduling benchmark records and export reproducible figures."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'results' / 'jssp_core'
FIGURES = ROOT / 'figures' / 'jssp_core' / 'benchmark'
SOLVERS = ['spt', 'mwr', 'fddmwr', 'mor', 'est', 'random',
           'nondelay_spt', 'nondelay_mwr', 'nondelay_fddmwr',
           'cp_sat_1s', 'cp_sat_5s']
LABELS = {'nondelay_spt':'ND-SPT', 'nondelay_mwr':'ND-MWR',
          'nondelay_fddmwr':'ND-FDD/MWR', 'fddmwr':'FDD/MWR',
          'cp_sat_1s':'CP-SAT 1s', 'cp_sat_5s':'CP-SAT 5s'}


def label(name):
    return LABELS.get(name, name.upper())


def load_results():
    df = pd.read_csv(RESULTS / 'scalability_benchmark.csv')
    if df.duplicated(['instance_id', 'solver']).any():
        raise ValueError('Duplicate instance/solver records')
    if df.groupby('instance_id')['instance_hash'].nunique().gt(1).any():
        raise ValueError('Different instance hashes for the same instance ID')
    for col in ['complete', 'valid', 'proven_optimal']:
        df[col] = df[col].astype(str).str.lower().map({'true':True, 'false':False})
        if df[col].isna().any():
            raise ValueError(f'Invalid boolean values in {col}')
    df['size'] = df['num_jobs'].astype(str) + 'x' + df['num_machines'].astype(str)
    df['success'] = df['complete'] & df['valid'] & df['makespan'].notna()
    df['optimal'] = df['success'] & df['proven_optimal']
    # Exclude failed schedules from solution quality metrics, not runtime/status.
    for col in ['makespan', 'lower_bound_gap_percent', 'machine_utilization_percent']:
        df.loc[~df['success'], col] = np.nan
    best = df.groupby('instance_id')['makespan'].transform('min')
    df['best_known_gap_percent'] = 100 * (df['makespan'] - best) / best
    return df


def summarize(df):
    keys = ['num_jobs', 'num_machines', 'size', 'solver']
    summary = df.groupby(keys, sort=True).agg(
        runs=('solver', 'size'), valid_runs=('success', 'sum'),
        optimal_runs=('optimal', 'sum'), mean_makespan=('makespan', 'mean'),
        std_makespan=('makespan', 'std'), mean_runtime_ms=('runtime_ms', 'mean'),
        median_runtime_ms=('runtime_ms', 'median'),
        mean_lb_gap=('lower_bound_gap_percent', 'mean'),
        mean_best_known_gap=('best_known_gap_percent', 'mean'),
        mean_utilization=('machine_utilization_percent', 'mean')
    ).reset_index()
    summary['success_rate'] = 100 * summary['valid_runs'] / summary['runs']
    summary['optimal_rate'] = 100 * summary['optimal_runs'] / summary['runs']
    summary.to_csv(RESULTS / 'benchmark_summary.csv', index=False)
    status = df.groupby(['size', 'solver', 'status']).size().rename('count').reset_index()
    status.to_csv(RESULTS / 'solver_status_summary.csv', index=False)
    return summary


def save(fig, filename):
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print('Saved:', filename)


def line_plot(summary, sizes, metric, ylabel, filename, log=False):
    fig, ax = plt.subplots(figsize=(11, 6))
    for name in SOLVERS:
        sub = summary[summary.solver == name].set_index('size').reindex(sizes)
        ax.plot(sizes, sub[metric], marker='o', label=label(name))
        if metric == 'mean_runtime_ms':
            failed = sub['valid_runs'].eq(0)
            ax.scatter(np.array(sizes)[failed], sub.loc[failed, metric], marker='x', s=100, color='black', zorder=5)
    if log:
        ax.set_yscale('log')
    ax.set(xlabel='Jobs x Machines', ylabel=ylabel, title=ylabel + ' by problem size')
    ax.grid(alpha=.25)
    ax.legend(ncol=2, fontsize=8)
    if metric == 'mean_runtime_ms':
        ax.text(.01,.01,'Black x: no valid schedules; runtime includes unsuccessful attempts.', transform=ax.transAxes, fontsize=8)
    save(fig, filename)


def plot_status(df, sizes):
    cp = df[df.solver_type == 'cp_sat']
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, name in zip(axes, ['cp_sat_1s', 'cp_sat_5s']):
        tab = pd.crosstab(cp.loc[cp.solver == name, 'size'], cp.loc[cp.solver == name, 'status']).reindex(sizes).fillna(0)
        if tab.shape[1]:
            rates = tab.div(tab.sum(axis=1).replace(0, np.nan), axis=0)*100
            rates.plot.bar(stacked=True, ax=ax)
        ax.set(title=label(name), xlabel='Jobs x Machines', ylabel='Run share (%)', ylim=(0,100))
        ax.tick_params(axis='x', rotation=0)
    save(fig, 'cp_sat_status.png')


def plot_tradeoff(summary, sizes):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, size in zip(axes.flat, sizes):
        sub = summary[(summary['size'] == size) & (summary.valid_runs > 0)]
        for name in SOLVERS:
            row = sub[sub.solver == name]
            if not row.empty:
                ax.scatter(row.mean_runtime_ms, row.mean_makespan, label=label(name))
        ax.set(xscale='log', title=size, xlabel='Mean runtime (ms)', ylabel='Mean makespan')
        ax.grid(alpha=.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=6, fontsize=8)
    fig.subplots_adjust(top=.89)
    # Keep the shared legend clear of the panels.
    fig.tight_layout(rect=(0,0,1,.90))
    fig.savefig(FIGURES / 'quality_vs_runtime.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    print('Saved: quality_vs_runtime.png')


def plot_nondelay(df, sizes):
    pivot = df.pivot(index=['instance_id', 'size'], columns='solver', values='makespan')
    fig, ax = plt.subplots(figsize=(10, 5))
    for base in ['spt', 'mwr', 'fddmwr']:
        improvement = 100 * (pivot[base] - pivot['nondelay_' + base]) / pivot[base]
        mean = improvement.groupby(level='size').mean().reindex(sizes)
        ax.plot(sizes, mean, marker='o', label=label(base))
    ax.axhline(0, color='gray', linewidth=1)
    ax.set(title='Paired improvement from NonDelay', xlabel='Jobs x Machines', ylabel='Mean per-instance improvement (%)')
    ax.legend(); ax.grid(alpha=.25)
    save(fig, 'nondelay_improvement.png')


def plot_boxplots(df, sizes):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, size in zip(axes.flat, sizes):
        subset = df[df['size'] == size]
        data = [subset.loc[subset.solver == name, 'lower_bound_gap_percent'].dropna().to_numpy() for name in SOLVERS]
        present = [(name, arr) for name, arr in zip(SOLVERS, data) if len(arr)]
        if present:
            ax.boxplot([arr for name, arr in present], showmeans=True)
            ax.set_xticks(range(1, len(present)+1), [label(name) for name, arr in present], rotation=60, fontsize=8)
        ax.set(title=size, ylabel='Lower-bound gap (%)')
        ax.grid(axis='y', alpha=.2)
    save(fig, 'performance_boxplots.png')


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = load_results()
    sizes = df[['num_jobs','num_machines','size']].drop_duplicates().sort_values(['num_jobs','num_machines'])['size'].tolist()
    summary = summarize(df)
    print('Runs:', len(df), '| Valid:', df.success.sum(), '| Proven optimal:', df.optimal.sum())
    print(summary[['size','solver','valid_runs','mean_makespan','mean_runtime_ms','mean_lb_gap']].round(3).to_string(index=False))
    line_plot(summary, sizes, 'mean_makespan', 'Mean makespan', 'makespan_comparison.png', log=True)
    line_plot(summary, sizes, 'mean_runtime_ms', 'Mean runtime (ms)', 'runtime_scalability.png', log=True)
    line_plot(summary, sizes, 'mean_lb_gap', 'Mean lower-bound gap (%)', 'lower_bound_gap.png', log=True)
    plot_status(df, sizes)
    plot_tradeoff(summary, sizes)
    plot_nondelay(df, sizes)
    plot_boxplots(df, sizes)


if __name__ == '__main__':
    main()
