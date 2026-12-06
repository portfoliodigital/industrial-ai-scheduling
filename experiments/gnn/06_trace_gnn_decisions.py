import csv
import torch

from pathlib import Path
from time import perf_counter
from statistics import mean

from jssp_core.instances.jssp import (
    get_ft06_instance,
)

from jssp_gnn.solver import GnnMatrixSolver

from torchrl.envs.utils import (
    ExplorationType,
    set_exploration_type,
)


# ==================================================
# 1. Configure experiment paths
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PACKAGE = (
    PROJECT_ROOT
    / "external"
    / "unified-graph-rl-jssp"
    / "examples"
    / "20x20_model.tar.gz"
)

RESULT_DIR = PROJECT_ROOT / "results" / "gnn"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

KNOWN_OPTIMUM = 55


# ==================================================
# 2. Initialize instance and pretrained solver
# ==================================================

instance = get_ft06_instance()

solver = GnnMatrixSolver.from_package(
    str(MODEL_PACKAGE),
    device="cpu",
)

env = solver._create_not_random_env(instance)

solver._load_model(env)

policy = solver.policy_module

policy.eval()

td = env.reset()

num_operations = sum(
    len(job) for job in instance
)

print("\n=== Experiment Configuration ===")

print("Instance: FT06")

print("Operations:", num_operations)

print("Device:", solver.device)

print("Policy:", type(policy).__name__)


# ==================================================
# 3. Define experiment containers
# ==================================================

decision_records = []

candidate_records = []

decision_sequence = []

inference_times = []

step = 0


# ==================================================
# 4. Start the scheduling loop
# ==================================================

with (
    torch.no_grad(),
    set_exploration_type(
        ExplorationType.DETERMINISTIC
    )
):

    while not bool(td["done"].item()):

        step += 1

        if step > num_operations:

            raise RuntimeError(
                "Unexpected number of scheduling steps"
            )

        schedule = env.env.schedule

        mask = td["mask"].clone()

        valid_actions = torch.where(mask)[0]

        if len(valid_actions) == 0:

            raise RuntimeError(
                "No valid action before completion"
            )

        # ==========================================
        # 5. Run the pretrained GNN policy
        # ==========================================

        start = perf_counter()

        policy_output = policy(td)

        inference_ms = (
            perf_counter() - start
        ) * 1000

        inference_times.append(inference_ms)

        logits = policy_output["logits"]

        action = int(
            policy_output["action"].item()
        )

        masked_logits = logits.masked_fill(
            ~mask,
            float("-inf")
        )

        probabilities = torch.softmax(
            masked_logits,
            dim=-1,
        )

        if not bool(mask[action].item()):

            raise RuntimeError(
                f"Invalid action selected: {action}"
            )

        # ==========================================
        # 6. Inspect all valid candidates
        # ==========================================

        candidates = []

        for candidate in valid_actions:

            candidate_id = int(candidate.item())

            job_id, op_id = (
                schedule.flat_index_to_job_op(
                    candidate_id
                )
            )

            machine_id, duration = (
                instance[job_id][op_id]
            )

            remaining_work = sum(
                processing_time
                for _, processing_time
                in instance[job_id][op_id:]
            )

            job_ready_time = (
                schedule.job_ready_time[job_id]
            )

            machine_ready_time = (
                schedule.machine_ready_time.get(
                    machine_id, 0.0
                )
            )

            earliest_start = (
                schedule.get_earliest_start_time(
                    job_id,
                    op_id,
                )
            )

            record = {
                "step": step,
                "action": candidate_id,
                "job_id": job_id,
                "op_id": op_id,
                "machine_id": machine_id,
                "duration": duration,
                "remaining_work": remaining_work,
                "job_ready_time": job_ready_time,
                "machine_ready_time": machine_ready_time,
                "earliest_start": earliest_start,
                "logit": logits[candidate_id].item(),
                "probability": probabilities[
                    candidate_id
                ].item(),
                "selected": candidate_id == action,
            }

            candidates.append(record)

            candidate_records.append(record)

        # ==========================================
        # 7. Compare local heuristic decisions
        # ==========================================

        spt_candidate = min(
            candidates,
            key=lambda c: (
                c["duration"],
                c["action"],
            )
        )

        mwr_candidate = max(
            candidates,
            key=lambda c: (
                c["remaining_work"],
                -c["action"],
            )
        )

        est_candidate = min(
            candidates,
            key=lambda c: (
                c["earliest_start"],
                c["action"],
            )
        )

        selected = next(
            c for c in candidates
            if c["action"] == action
        )

        selected_job = selected["job_id"]

        selected_op = selected["op_id"]

        selected_machine = selected["machine_id"]

        duration = selected["duration"]

        partial_makespan_before = (
            schedule.get_makespan()
        )

        # ==========================================
        # 8. Display decision information
        # ==========================================

        print(
            f"\n{'=' * 65}"
        )

        print(f"Decision {step}/{num_operations}")

        print(
            f"{'Action':>8}"
            f"{'Job':>6}"
            f"{'Op':>5}"
            f"{'Mach':>6}"
            f"{'Dur':>6}"
            f"{'MWR':>7}"
            f"{'EST':>8}"
            f"{'Logit':>10}"
            f"{'Prob':>10}"
        )

        for c in sorted(
            candidates,
            key=lambda c: c["logit"],
            reverse=True,
        ):

            marker = (
                " <-- Selected"
                if c["selected"]
                else ""
            )

            print(
                f"{c['action']:>8}"
                f"{c['job_id']:>6}"
                f"{c['op_id']:>5}"
                f"{c['machine_id']:>6}"
                f"{c['duration']:>6}"
                f"{c['remaining_work']:>7}"
                f"{c['earliest_start']:>8.1f}"
                f"{c['logit']:>10.4f}"
                f"{c['probability']:>10.4f}"
                + marker
            )

        # ==========================================
        # 9. Execute the selected action
        # ==========================================

        transition = env.step(policy_output)

        next_td = transition["next"]

        updated_schedule = env.env.schedule

        actual_start = updated_schedule.scheduled[
            (selected_job, selected_op)
        ]

        actual_end = actual_start + duration

        partial_makespan_after = (
            updated_schedule.get_makespan()
        )

        reward = float(
            next_td["reward"].item()
        )

        terminated = bool(
            next_td["terminated"].item()
        )

        truncated = bool(
            next_td["truncated"].item()
        )

        # ==========================================
        # 10. Record the state transition
        # ==========================================

        decision_record = {
            "step": step,
            "num_valid_actions": len(candidates),
            "selected_action": action,
            "job_id": selected_job,
            "op_id": selected_op,
            "machine_id": selected_machine,
            "duration": duration,
            "remaining_work": selected[
                "remaining_work"
            ],
            "logit": selected["logit"],
            "probability": selected["probability"],
            "job_ready_time_before": selected[
                "job_ready_time"
            ],
            "machine_ready_time_before": selected[
                "machine_ready_time"
            ],
            "start_time": actual_start,
            "end_time": actual_end,
            "partial_makespan_before": (
                partial_makespan_before
            ),
            "partial_makespan_after": (
                partial_makespan_after
            ),
            "makespan_increment": (
                partial_makespan_after
                - partial_makespan_before
            ),
            "spt_action": spt_candidate["action"],
            "mwr_action": mwr_candidate["action"],
            "est_action": est_candidate["action"],
            "matches_spt": (
                action == spt_candidate["action"]
            ),
            "matches_mwr": (
                action == mwr_candidate["action"]
            ),
            "matches_est": (
                action == est_candidate["action"]
            ),
            "reward": reward,
            "inference_ms": inference_ms,
            "terminated": terminated,
            "truncated": truncated,
        }

        decision_records.append(decision_record)

        decision_sequence.append(action)

        # ==========================================
        # 11. Display the updated schedule
        # ==========================================

        print(
            f"\nGNN selected: "
            f"J{selected_job}O{selected_op}"
        )

        print(
            "SPT action:",
            spt_candidate["action"]
        )

        print(
            "MWR action:",
            mwr_candidate["action"]
        )

        print(
            "EST action:",
            est_candidate["action"]
        )

        print("Machine:", selected_machine)

        print("Start time:", actual_start)

        print("End time:", actual_end)

        print(
            "Partial makespan:",
            partial_makespan_after
        )

        print(
            "Job next operations:",
            updated_schedule.job_next_op
        )

        print(
            f"Inference time: "
            f"{inference_ms:.3f} ms"
        )

        print("Reward:", reward)

        # Advance to the next state

        td = next_td


# ==================================================
# 12. Validate the final schedule
# ==================================================

final_schedule = env.env.schedule

makespan = final_schedule.get_makespan()

valid, violations = (
    final_schedule.validate_schedule()
)

complete = final_schedule.is_complete()

optimality_gap = (
    (makespan - KNOWN_OPTIMUM)
    / KNOWN_OPTIMUM
    * 100
)

print("\n=== Final Schedule ===")

print("Decisions:", step)

print("Makespan:", makespan)

print("Complete:", complete)

print("Valid:", valid)

print("Violations:", violations)

print(
    f"Optimality gap: "
    f"{optimality_gap:.2f}%"
)

if not complete or not valid:

    raise RuntimeError(
        "Incomplete or invalid final schedule"
    )


# ==================================================
# 13. Analyze decision statistics
# ==================================================

print("\n=== Decision Statistics ===")

print("Actual GNN decision sequence:")

print(decision_sequence)

print(
    "Total candidate evaluations:",
    len(candidate_records)
)

print(
    f"Mean selected probability: "
    f"{mean(r['probability'] for r in decision_records):.6f}"
)

print(
    f"Mean policy inference time: "
    f"{mean(inference_times):.3f} ms"
)

print(
    f"Total policy inference time: "
    f"{sum(inference_times):.3f} ms"
)

for name in ["spt", "mwr", "est"]:

    matches = sum(
        record[f"matches_{name}"]
        for record in decision_records
    )

    rate = (
        matches / len(decision_records) * 100
    )

    print(
        f"GNN vs {name.upper()}: "
        f"{matches}/{len(decision_records)} "
        f"({rate:.2f}%)"
    )


# ==================================================
# 14. Save experiment results
# ==================================================

def save_csv(path, records):

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys()),
        )

        writer.writeheader()

        writer.writerows(records)


decision_path = (
    RESULT_DIR
    / "ft06_gnn_decision_trace.csv"
)

candidate_path = (
    RESULT_DIR
    / "ft06_gnn_candidate_scores.csv"
)

save_csv(
    decision_path,
    decision_records,
)

save_csv(
    candidate_path,
    candidate_records,
)

print("\nDecision trace saved:", decision_path)

print("Candidate scores saved:", candidate_path)

env.close()


# ==================================================
# 15. Compare with the official solver
# ==================================================

official_schedule = solver.solve(
    get_ft06_instance()
)

official_makespan = (
    official_schedule.get_makespan()
)

same_schedule = (
    final_schedule.scheduled
    == official_schedule.scheduled
)

print("\n=== Official Solver Verification ===")

print("Manual rollout makespan:", makespan)

print("Official rollout makespan:", official_makespan)

print(
    "Makespan matches:",
    makespan == official_makespan
)

print("Complete schedule matches:", same_schedule)

print("\nGNN decision tracing completed.")