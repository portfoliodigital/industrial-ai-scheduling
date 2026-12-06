"""Top-K deterministic lookahead with a shared non-delay MWR completion policy."""
import argparse
import csv
import hashlib
import json
import os
import random
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from statistics import median, mean
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'external/unified-graph-rl-jssp/examples/20x20_model.tar.gz'
SIZES = ['6x6','10x10','15x15','20x20','30x20','50x50']
HEURISTICS = ['nondelay_spt','nondelay_mwr','nondelay_fddmwr']
SEARCH = ['gnn_unrestricted','gnn_delta_0','gnn_delta_20','gnn_top2','gnn_top3','gnn_nd_top2','gnn_nd_top3','mwr_nd_top2','mwr_nd_top3']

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

def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':')).encode()).hexdigest()

def key(r):
    return r['size'], int(r['seed']), int(r['repeat']), r['method']

def valid_row(r):
    return str(r['valid']) == 'True' and str(r['complete']) == 'True' and r['makespan'] != ''

def summarize(rows, out):
    groups = {}
    for r in rows:
        groups.setdefault((r['size'], int(r['seed']), r['method']), []).append(r)
    summary = []
    for (size, seed, method), group in groups.items():
        good = [r for r in group if valid_row(r)]
        summary.append(dict(size=size, seed=seed, method=method, runs=len(group), valid_runs=len(good), median_makespan=median(float(r['makespan']) for r in good) if good else '', median_runtime_ms=median(float(r['runtime_ms']) for r in good) if good else ''))
    atomic_csv(out/'summary.csv', summary)
    paired=[]
    for size,seed,method in groups:
        if method not in SEARCH or method=='gnn_unrestricted':
            continue
        required=[method,'gnn_unrestricted',*HEURISTICS]
        if not all((size,seed,m) in groups for m in required):
            continue
        g=[next(x for x in summary if (x['size'],x['seed'],x['method'])==(size,seed,m)) for m in required]
        if any(x['valid_runs']!=x['runs'] or x['median_makespan']=='' for x in g):
            continue
        c,b=map(lambda x:float(x['median_makespan']),g[:2])
        h=min(float(x['median_makespan']) for x in g[2:])
        paired.append(dict(size=size,seed=seed,method=method,makespan=c,unrestricted=b,best_nd_heuristic=h,improvement_vs_unrestricted_percent=100*(1-c/b),gap_vs_best_nd_percent=100*(c/h-1),runtime_ms=g[0]['median_runtime_ms']))
    atomic_csv(out/'paired.csv',paired)

def remaining_work(instance):
    suffix = []
    for job in instance:
        row = [0] * (len(job) + 1)
        for i in range(len(job)-1, -1, -1):
            row[i] = row[i+1] + job[i][1]
        suffix.append(row)
    return suffix


def completion_cost(schedule, first_job, suffix):
    # Copy only mutable state. The route and duration data remain read-only.
    route = schedule.instance
    pos = list(schedule.job_next_op)
    jr = list(schedule.job_ready_time)
    mr = [schedule.machine_ready_time.get(m, 0.0) for m in range(schedule.num_machines)]
    def apply(j):
        m, p = route[j][pos[j]]
        finish = max(jr[j], mr[m]) + p
        jr[j] = mr[m] = finish
        pos[j] += 1
    apply(first_job)
    while True:
        best = None
        for j, job in enumerate(route):
            o = pos[j]
            if o == len(job):
                continue
            m, _ = job[o]
            rank = (max(jr[j], mr[m]), -suffix[j][o], j)
            if best is None or rank < best:
                best = rank
        if best is None:
            return max(jr)
        apply(best[2])


def rollout(solver, instance, method):
    env = solver._create_not_random_env(instance)
    try:
        solver._load_model(env)
        policy = solver.policy_module
        policy.eval()
        actor = next(m for m in policy.modules() if isinstance(m, SB3LikeActorMatrix))
        if actor.forward_type != 'operation':
            raise RuntimeError('Operation policy required')
        use_gnn = method.startswith('gnn_')
        k = int(method[-1]) if 'top' in method else 1
        delta = 0 if '_nd_' in method or method == 'gnn_delta_0' else 20 if method == 'gnn_delta_20' else None
        seq = []
        restricted = before = after = calls = overrides = 0
        wait = 0.0
        suffix = remaining_work(instance)
        with torch.no_grad():
            td = env.reset()
            core = env.base_env.env
            schedule = core.schedule
            provider = core.observation_provider
            if provider.name != 'lb_bipartite_non_overlapping_gnn':
                raise RuntimeError('Unexpected observation provider')
            x, edges = td['observation','node_feats'], td['observation','edge_index']
            mapping = [[] for _ in range(schedule.num_machines)]
            for j, job in enumerate(instance):
                for o, (m, _) in enumerate(job):
                    mapping[m].append((j,o))
            schedule.get_operations_on_machine = lambda m: mapping[m]
            start = perf_counter()
            while not schedule.is_complete():
                mask = torch.from_numpy(schedule.get_valid_operation_mask())
                ids = torch.where(mask)[0].tolist()
                pairs = {a: schedule.flat_index_to_job_op(a) for a in ids}
                starts = {a: schedule.get_earliest_start_time(*pairs[a]) for a in ids}
                earliest = min(starts.values())
                legal = [a for a in ids if delta is None or starts[a] <= earliest + delta + 1e-9]
                before += len(ids); after += len(legal); restricted += int(len(legal)<len(ids))
                if use_gnn:
                    h,g,_ = actor.shared_extractor(x,edges)
                    scores = actor.policy_head(concat_node_graph_features(h[:mask.numel()][legal],g)).squeeze(-1).tolist()
                    ranked = sorted(zip(legal,scores),key=lambda p:(-p[1],p[0]))
                    ranked = [a for a,_ in ranked]
                else:
                    ranked = sorted(legal,key=lambda a:(-suffix[pairs[a][0]][pairs[a][1]],a))
                candidates = ranked[:k]
                action = candidates[0]
                if len(candidates)>1:
                    costs = [completion_cost(schedule,pairs[a][0],suffix) for a in candidates]
                    calls += len(costs)
                    action = candidates[min(range(len(costs)),key=lambda i:(costs[i],i))]
                    overrides += int(action != candidates[0])
                wait += starts[action]-earliest
                j,o = pairs[action]
                if schedule.job_next_op[j]!=o or not schedule.schedule_job(j):
                    raise RuntimeError('Invalid transition')
                seq.append(action)
                if use_gnn:
                    x = torch.from_numpy(provider._build_node_features(schedule))
            elapsed = (perf_counter()-start)*1000
        valid, violations = schedule.validate_schedule()
        if not valid or not schedule.is_complete():
            raise RuntimeError(str(violations))
        return dict(runtime_ms=elapsed, sequence=seq, schedule=dict(schedule.scheduled), makespan=schedule.get_makespan(), restricted_steps=restricted, original_total=before, candidate_total=after, wait_total=wait, rollout_calls=calls, overrides=overrides)
    finally:
        env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sizes',nargs='+',choices=SIZES,default=['20x20'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44,45,46])
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--methods',nargs='+',choices=HEURISTICS+SEARCH,default=HEURISTICS+SEARCH)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--reference-csv',type=Path,default=ROOT/'results/benchmark/scalability/20261206_123212_417153/benchmark.csv')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--status',action='store_true')
    a=p.parse_args()
    if min(a.repeats,a.threads)<1 or any(len(set(v))!=len(v) for v in (a.sizes,a.seeds,a.methods)):
        p.error('Invalid or duplicate settings')
    if (a.resume or a.status) and not a.output_dir:
        p.error('--output-dir required')
    out=(a.output_dir or ROOT/'results/benchmark/nondelay_gnn'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    settings=dict(sizes=a.sizes,seeds=a.seeds,repeats=a.repeats,threads=a.threads,methods=a.methods)
    methods=a.methods
    expected=[]
    for size in a.sizes:
        for seed in a.seeds:
            for r in range(1,a.repeats+1):
                shift=(r-1)%len(methods)
                expected.extend((size,seed,r,m) for m in methods[shift:]+methods[:shift])
    path=out/'benchmark.csv'
    rows=[]
    if a.resume or a.status:
        old=json.loads((out/'config.json').read_text())
        if old['settings']!=settings:
            p.error('Resume settings must match saved settings')
        if path.exists():
            with path.open(newline='') as f: rows=list(csv.DictReader(f))
    done={key(r):r for r in rows}
    if len(done)!=len(rows) or not set(done).issubset(expected):
        raise RuntimeError('Invalid checkpoint keys')
    print(f'Results: {out}\nSaved: {len(done)}/{len(expected)}',flush=True)
    if a.status:
        print('Next:',next((k for k in expected if k not in done),'COMPLETE'))
        return
    global torch, SB3LikeActorMatrix, concat_node_graph_features, ExplorationType, set_exploration_type
    import torch
    from jssp_gnn.modules.graph_matrix import SB3LikeActorMatrix
    from jssp_gnn.utils.tensor_ops import concat_node_graph_features
    from torchrl.envs.utils import ExplorationType, set_exploration_type
    from jssp_gnn.solver import GnnMatrixSolver
    from jssp_core.instances.jssp import generate_random_jssp_instance, validate_instance, get_ft06_instance
    from jssp_core.solver.heuristics import job_heuristic_factory, heuristic_rng
    fingerprints={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in (Path(__file__).resolve(),PACKAGE)}
    reference={}
    if a.reference_csv.is_file():
        fingerprints['reference_csv']=hashlib.sha256(a.reference_csv.read_bytes()).hexdigest()
        with a.reference_csv.open(newline='') as f:
            for r in csv.DictReader(f):
                k=(r['size'],int(r['seed']))
                v=reference.setdefault(k,{'hash':r['instance_hash'],'gnn':set(),'sequence':set(),'schedule':set()})
                if v['hash']!=r['instance_hash']: raise RuntimeError('Inconsistent reference hash')
                if r['method']=='gnn_optimized' and valid_row(r):
                    v['gnn'].add(float(r['makespan'])); v['sequence'].add(r['sequence_hash']); v['schedule'].add(r['schedule_hash'])
    else:
        print('Reference CSV missing; prior benchmark equivalence cannot be checked.',flush=True)
    if a.resume:
        if old['hashes']!=fingerprints: raise RuntimeError('Code, model or reference changed')
    else:
        out.mkdir(parents=True,exist_ok=False)
        (out/'config.json').write_text(json.dumps(dict(settings=settings,hashes=fingerprints),indent=2))
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    solver=GnnMatrixSolver.from_package(str(PACKAGE),device='cpu')
    rollout(solver,get_ft06_instance(),'gnn_unrestricted')
    for size in a.sizes:
        jobs,machines=map(int,size.split('x'))
        for seed in a.seeds:
            pending=[k for k in expected if k[:2]==(size,seed) and k not in done]
            if not pending: continue
            random.seed(seed)
            instance=generate_random_jssp_instance(jobs,machines,1,99)
            ok,issues=validate_instance(instance)
            if not ok: raise RuntimeError(issues)
            ih=instance.get_hash(); lb=instance.get_lower_bound()
            ref=reference.get((size,seed))
            if ref and ref['hash']!=ih: raise RuntimeError('Reference instance mismatch')
            if any(r['instance_hash']!=ih for r in rows if key(r)[:2]==(size,seed)): raise RuntimeError('Checkpoint instance mismatch')
            for k in pending:
                _,_,rep,method=k
                data=deepcopy(instance)
                print(f'Running {size} seed={seed} r={rep}/{a.repeats} {method}',flush=True)
                start=perf_counter(); c=loop=''; seq=plan=''; restricted=before=after=wait=''; match=''; calls=overrides=''
                if method in SEARCH:
                    result=rollout(solver,data,method)
                    runtime=(perf_counter()-start)*1000
                    c=result['makespan']; loop=result['runtime_ms']
                    seq=digest(result['sequence']); plan=digest(sorted((j,o,t) for (j,o),t in result['schedule'].items()))
                    restricted=result['restricted_steps']; before=result['original_total']; after=result['candidate_total']; wait=result['wait_total']; calls=result['rollout_calls']; overrides=result['overrides']
                    if method=='gnn_unrestricted' and ref and ref['gnn']:
                        match=c in ref['gnn'] and seq in ref['sequence'] and plan in ref['schedule']
                        if not match: raise RuntimeError('Unrestricted baseline differs from Module 06.2')
                else:
                    heuristic_rng.seed(seed)
                    schedule=job_heuristic_factory(method).solve(data)
                    runtime=(perf_counter()-start)*1000
                    valid,violations=schedule.validate_schedule()
                    if not valid or not schedule.is_complete(): raise RuntimeError(str(violations))
                    c=schedule.get_makespan()
                if c<lb: raise RuntimeError('Makespan below lower bound')
                row=dict(size=size,seed=seed,repeat=rep,method=method,instance_hash=ih,reference_hash_match=(ref['hash']==ih if ref else ''),baseline_match=match,makespan=c,lower_bound=lb,lower_bound_gap_percent=100*(c/lb-1),runtime_ms=runtime,gnn_loop_ms=loop,restricted_steps=restricted,original_candidate_total=before,filtered_candidate_total=after,selected_est_slack_sum=wait,rollout_calls=calls,rollout_overrides=overrides,status='FEASIBLE',valid=True,complete=True,sequence_hash=seq,schedule_hash=plan)
                rows.append(row); done[k]=row
                atomic_csv(path,rows); summarize(rows,out)
                print(f'SAVED {len(done)}/{len(expected)} Cmax={c} ms={runtime:.3f}',flush=True)
    summarize(rows,out)
    print(f'Finished: {out}',flush=True)

if __name__=='__main__':
    main()
