import csv
import random

from pathlib import Path
from time import perf_counter
from copy import deepcopy

from ortools.sat.python import cp_model

from jssp_core.instances.jssp import (
    generate_random_jssp_instance,
    validate_instance,
)

from jssp_core.solver.heuristics import (
    job_heuristic_factory,
    heuristic_rng,
)

from jssp_core.solver.optimal import JSSPOptimalSolver


# ==================================================
# 1. Benchmark configuration
# ==================================================

INSTANCE_SIZES = [
    (6, 6),
    (10, 10),
    (15, 15),
    (20, 20),
    (30, 20),
    (50, 50),
]

SEEDS = [42, 43, 44, 45, 46]

MIN_DURATION = 1
MAX_DURATION = 99

HEURISTIC_NAMES = [
    "spt",
    "mwr",
    "fddmwr",
    "mor",
    "est",
    "random",
    "nondelay_spt",
    "nondelay_mwr",
    "nondelay_fddmwr",
]

CP_SAT_TIME_LIMITS = [1, 5]


# ==================================================
# 2. Configure output directory
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "results" / "jssp_core"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_FILE = RESULTS_DIR / "scalability_benchmark.csv"


# ==================================================
# 3. Generate reproducible JSSP instances
# ==================================================

def create_instance(num_jobs, num_machines, seed):

    random.seed(seed)

    instance = generate_random_jssp_instance(
        num_jobs=num_jobs,
        num_machines=num_machines,
        min_duration=MIN_DURATION,
        max_duration=MAX_DURATION
    )

    is_valid, violations = validate_instance(instance)

    if not is_valid:
        raise ValueError(
            f"Invalid instance: {violations}"
        )

    return instance


# ==================================================
# 4. Evaluate a schedule
# ==================================================

def evaluate_schedule(schedule, instance):

    lower_bound = instance.get_lower_bound()

    if schedule is None:

        return {
            "makespan": None,
            "lower_bound_gap_percent": None,
            "machine_utilization_percent": None,
            "complete": False,
            "valid": False,
            "violations": "",
        }

    makespan = schedule.get_makespan()

    is_complete = schedule.is_complete()

    is_valid, violations = schedule.validate_schedule()

    # Calculate gap relative to the theoretical lower bound
    lower_bound_gap = (
        (makespan - lower_bound)
        / lower_bound
        * 100
    )

    # Calculate total processing workload
    total_workload = sum(
        duration
        for job in instance
        for _, duration in job
    )

    # Calculate average machine utilization
    machine_utilization = (
        total_workload
        / (instance.num_machines() * makespan)
        * 100
    ) if makespan > 0 else None

    return {
        "makespan": makespan,
        "lower_bound_gap_percent": lower_bound_gap,
        "machine_utilization_percent": machine_utilization,
        "complete": is_complete,
        "valid": is_valid,
        "violations": str(violations),
    }


# ==================================================
# 5. Run a heuristic solver
# ==================================================

def run_heuristic(instance, solver_name, seed):

    heuristic_rng.seed(seed)

    heuristic = job_heuristic_factory(solver_name)

    instance_copy = deepcopy(instance)

    # Measure solver runtime
    start_time = perf_counter()

    schedule = heuristic.solve(instance_copy)

    runtime_ms = (
        perf_counter() - start_time
    ) * 1000

    # Evaluate outside the timed section
    metrics = evaluate_schedule(schedule, instance)

    return {
        "solver": solver_name,
        "solver_type": "heuristic",
        "time_limit_seconds": None,
        "runtime_ms": runtime_ms,
        "status": "COMPLETED" if metrics["complete"]
                  else "INCOMPLETE",
        "proven_optimal": False,
        **metrics,
    }


# ==================================================
# 6. Run the CP-SAT solver
# ==================================================

def run_cp_sat(instance, time_limit):

    optimizer = JSSPOptimalSolver(
        time_limit_seconds=time_limit
    )

    instance_copy = deepcopy(instance)

    start_time = perf_counter()

    schedule, status = optimizer.solve_optimal(
        instance=instance_copy,
        time_limit_seconds=time_limit,
        verbose=False
    )

    runtime_ms = (
        perf_counter() - start_time
    ) * 1000

    status_name = optimizer._get_status_string(status)

    metrics = evaluate_schedule(schedule, instance)

    return {
        "solver": f"cp_sat_{time_limit}s",
        "solver_type": "cp_sat",
        "time_limit_seconds": time_limit,
        "runtime_ms": runtime_ms,
        "status": status_name,
        "proven_optimal": status == cp_model.OPTIMAL,
        **metrics,
    }


# ==================================================
# 7. Print individual benchmark results
# ==================================================

def print_result(result):

    makespan = result["makespan"]

    makespan_text = (
        f"{makespan:.1f}"
        if makespan is not None
        else "N/A"
    )

    print(
        f"{result['solver']:<22}"
        f"Makespan: {makespan_text:>10}  "
        f"Runtime: {result['runtime_ms']:>10.3f} ms  "
        f"Status: {result['status']}",
        flush=True
    )


# ==================================================
# 8. Define CSV columns
# ==================================================

FIELDNAMES = [
    "instance_id",
    "instance_hash",
    "seed",
    "num_jobs",
    "num_machines",
    "num_operations",
    "min_duration",
    "max_duration",
    "lower_bound",
    "solver",
    "solver_type",
    "time_limit_seconds",
    "makespan",
    "lower_bound_gap_percent",
    "machine_utilization_percent",
    "runtime_ms",
    "status",
    "proven_optimal",
    "complete",
    "valid",
    "violations",
    "error",
]


# ==================================================
# 9. Execute benchmark
# ==================================================

def main():

    all_results = []

    total_runs = (
        len(INSTANCE_SIZES)
        * len(SEEDS)
        * (
            len(HEURISTIC_NAMES)
            + len(CP_SAT_TIME_LIMITS)
        )
    )

    completed_runs = 0

    print("=== JSSP Scalability Benchmark ===")
    print("Total planned runs:", total_runs)

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=FIELDNAMES
        )

        writer.writeheader()

        for num_jobs, num_machines in INSTANCE_SIZES:

            for seed in SEEDS:

                # Generate one common instance for all solvers
                instance = create_instance(
                    num_jobs,
                    num_machines,
                    seed
                )

                instance_id = (
                    f"{num_jobs}x{num_machines}"
                    f"_seed_{seed}"
                )

                instance_info = {
                    "instance_id": instance_id,
                    "instance_hash": instance.get_hash(),
                    "seed": seed,
                    "num_jobs": num_jobs,
                    "num_machines": num_machines,
                    "num_operations": sum(
                        len(job) for job in instance
                    ),
                    "min_duration": MIN_DURATION,
                    "max_duration": MAX_DURATION,
                    "lower_bound": instance.get_lower_bound(),
                }

                print("\n" + "=" * 90)

                print(
                    f"Instance: {instance_id} | "
                    f"Lower bound: "
                    f"{instance_info['lower_bound']}"
                )

                print("=" * 90)

                # Define solver configurations
                solver_configs = [
                    (name, "heuristic", None)
                    for name in HEURISTIC_NAMES
                ]

                solver_configs += [
                    (f"cp_sat_{limit}s", "cp_sat", limit)
                    for limit in CP_SAT_TIME_LIMITS
                ]

                # Evaluate all solvers on the same instance
                for name, solver_type, limit in solver_configs:

                    try:

                        if solver_type == "heuristic":

                            result = run_heuristic(
                                instance,
                                name,
                                seed
                            )

                        else:

                            result = run_cp_sat(
                                instance,
                                limit
                            )

                        result["error"] = ""

                    except Exception as error:

                        result = {
                            "solver": name,
                            "solver_type": solver_type,
                            "time_limit_seconds": limit,
                            "runtime_ms": None,
                            "status": "ERROR",
                            "proven_optimal": False,
                            "makespan": None,
                            "lower_bound_gap_percent": None,
                            "machine_utilization_percent": None,
                            "complete": False,
                            "valid": False,
                            "violations": "",
                            "error": str(error),
                        }

                    # Merge instance information and solver results
                    record = {
                        **instance_info,
                        **result
                    }

                    all_results.append(record)

                    # Write each result immediately
                    writer.writerow(record)
                    csv_file.flush()

                    completed_runs += 1

                    if result["status"] == "ERROR":

                        print(
                            f"{name}: ERROR - "
                            f"{result['error']}"
                        )

                    else:
                        print_result(result)

                    print(
                        f"Progress: "
                        f"{completed_runs}/{total_runs}"
                    )

    # Print final summary
    successful_runs = sum(
        result["complete"] and result["valid"]
        for result in all_results
    )

    optimal_runs = sum(
        result["proven_optimal"]
        for result in all_results
    )

    print("\n=== Benchmark Completed ===")

    print("Total runs:", len(all_results))
    print("Valid complete schedules:", successful_runs)
    print("Proven optimal solutions:", optimal_runs)

    print("Results saved to:")
    print(OUTPUT_FILE)


# ==================================================
# 10. Program entry point
# ==================================================

if __name__ == "__main__":

    main()