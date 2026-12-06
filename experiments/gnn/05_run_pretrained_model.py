import csv
import torch

from pathlib import Path
from time import perf_counter
from statistics import mean, median
from copy import deepcopy

from jssp_core.instances.jssp import (
    get_ft06_instance,
)

from jssp_gnn.solver import GnnMatrixSolver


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

NUM_REPEATS = 5


# ==================================================
# 2. Inspect runtime environment
# ==================================================

print("\n=== Runtime Environment ===")

print("PyTorch version:", torch.__version__)

print("CPU threads:", torch.get_num_threads())

print("Inter-op threads:", torch.get_num_interop_threads())

print("CUDA available:", torch.cuda.is_available())


# ==================================================
# 3. Initialize the pretrained solver
# ==================================================

start = perf_counter()

solver = GnnMatrixSolver.from_package(
    str(MODEL_PACKAGE),
    device="cpu",
)

setup_ms = (perf_counter() - start) * 1000

print("\n=== Solver Initialization ===")

print("Solver:", type(solver).__name__)

print("Checkpoint:", solver.model_path)

print(f"Setup time: {setup_ms:.3f} ms")

print(
    "Policy initialized:",
    solver.policy_module is not None
)


# ==================================================
# 4. Load the FT06 instance
# ==================================================

instance = get_ft06_instance()

print("\n=== FT06 Instance ===")

print("Jobs:", len(instance))

print("Operations:", sum(len(job) for job in instance))

print("Known optimum:", KNOWN_OPTIMUM)


# ==================================================
# 5. Define schedule evaluation function
# ==================================================

def evaluate_schedule(schedule, runtime_ms, run_id):

    makespan = schedule.get_makespan()

    complete = schedule.is_complete()

    valid, violations = schedule.validate_schedule()

    gap = (
        (makespan - KNOWN_OPTIMUM)
        / KNOWN_OPTIMUM
        * 100
    )

    if not complete or not valid:

        raise RuntimeError(
            f"Incomplete or invalid schedule: {violations}"
        )

    return {
        "run_id": run_id,
        "instance": "ft06",
        "solver": "pretrained_gnn",
        "makespan": makespan,
        "optimality_gap_percent": gap,
        "runtime_ms": runtime_ms,
        "complete": complete,
        "valid": valid,
    }


# ==================================================
# 6. Run the first complete GNN inference
# ==================================================

test_instance = deepcopy(instance)

start = perf_counter()

schedule = solver.solve(test_instance)

first_runtime_ms = (
    perf_counter() - start
) * 1000

first_result = evaluate_schedule(
    schedule,
    first_runtime_ms,
    "first",
)

print("\n=== First GNN Inference ===")

for key, value in first_result.items():

    print(f"{key}: {value}")

print(
    "Policy initialized:",
    solver.policy_module is not None
)


# ==================================================
# 7. Inspect the complete schedule
# ==================================================

print("\n=== Schedule Information ===")

print("Scheduled operations:")

print(schedule.get_scheduled_operations_count())

print("Remaining operations:")

print(schedule.get_remaining_operations_count())

print("Job next operations:")

print(schedule.job_next_op)

print("Job completion times:")

print(schedule.job_ready_time)

print("Machine completion times:")

print(dict(schedule.machine_ready_time))

print("\nChronological job sequence:")

print(schedule.get_action_sequence())


# ==================================================
# 8. Inspect all scheduled operations
# ==================================================

print("\n=== Scheduled Operations ===")

print(
    f"{'Job':>5}"
    f"{'Op':>5}"
    f"{'Machine':>10}"
    f"{'Start':>10}"
    f"{'Duration':>10}"
    f"{'End':>10}"
)

gantt_data = schedule.get_gantt_data()

for op in gantt_data:

    print(
        f"{op['job_id']:>5}"
        f"{op['op_id']:>5}"
        f"{op['machine']:>10}"
        f"{op['start_time']:>10.2f}"
        f"{op['duration']:>10.2f}"
        f"{op['end_time']:>10.2f}"
    )


# ==================================================
# 9. Calculate actual machine utilization
# ==================================================

makespan = schedule.get_makespan()

machine_workloads = {}

for job in instance:

    for machine_id, duration in job:

        machine_workloads[machine_id] = (
            machine_workloads.get(machine_id, 0)
            + duration
        )

machine_utilizations = {}

print("\n=== Machine Utilization ===")

for machine_id, workload in sorted(
    machine_workloads.items()
):

    utilization = workload / makespan * 100

    machine_utilizations[machine_id] = utilization

    print(
        f"Machine {machine_id}: "
        f"Workload = {workload}, "
        f"Utilization = {utilization:.2f}%"
    )

average_utilization = mean(
    machine_utilizations.values()
)

print(
    f"Average utilization: "
    f"{average_utilization:.2f}%"
)


# ==================================================
# 10. Run repeated inference
# ==================================================

results = [first_result]

runtimes = []

makespans = []

print("\n=== Repeated GNN Inference ===")

for i in range(NUM_REPEATS):

    test_instance = deepcopy(instance)

    start = perf_counter()

    repeated_schedule = solver.solve(
        test_instance
    )

    runtime_ms = (
        perf_counter() - start
    ) * 1000

    result = evaluate_schedule(
        repeated_schedule,
        runtime_ms,
        i + 1,
    )

    results.append(result)

    runtimes.append(runtime_ms)

    makespans.append(result["makespan"])

    print(
        f"Run {i + 1}: "
        f"Makespan = {result['makespan']}, "
        f"Runtime = {runtime_ms:.3f} ms"
    )


# ==================================================
# 11. Analyze inference performance
# ==================================================

print("\n=== Inference Statistics ===")

print("Makespans:", makespans)

print(
    "Consistent makespan:",
    all(m == makespan for m in makespans)
)

print(
    f"First inference: "
    f"{first_runtime_ms:.3f} ms"
)

print(
    f"Mean repeated runtime: "
    f"{mean(runtimes):.3f} ms"
)

print(
    f"Median repeated runtime: "
    f"{median(runtimes):.3f} ms"
)

print(
    f"Minimum runtime: "
    f"{min(runtimes):.3f} ms"
)

print(
    f"Maximum runtime: "
    f"{max(runtimes):.3f} ms"
)

print(
    f"Mean time per scheduled operation: "
    f"{mean(runtimes) / 36:.3f} ms"
)


# ==================================================
# 12. Save inference results
# ==================================================

result_file = (
    RESULT_DIR
    / "ft06_gnn_inference.csv"
)

with result_file.open(
    "w",
    newline="",
    encoding="utf-8",
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys()),
    )

    writer.writeheader()

    writer.writerows(results)

print("\nInference results saved:", result_file)


# ==================================================
# 13. Save scheduled operations
# ==================================================

schedule_file = (
    RESULT_DIR
    / "ft06_gnn_schedule.csv"
)

with schedule_file.open(
    "w",
    newline="",
    encoding="utf-8",
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(gantt_data[0].keys()),
    )

    writer.writeheader()

    writer.writerows(gantt_data)

print("Schedule saved:", schedule_file)

print("\nPretrained GNN inference completed.")