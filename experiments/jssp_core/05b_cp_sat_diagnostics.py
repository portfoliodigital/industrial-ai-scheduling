import random

from time import perf_counter

from ortools.sat.python import cp_model

from jssp_core.instances.jssp import (
    generate_random_jssp_instance,
)

from jssp_core.solver.optimal import JSSPOptimalSolver


# 1. Generate the same benchmark instance

random.seed(42)

instance = generate_random_jssp_instance(
    num_jobs=50,
    num_machines=50,
    min_duration=1,
    max_duration=99
)

print("Instance hash:", instance.get_hash())
print("Lower bound:", instance.get_lower_bound())


# 2. Initialize the original optimization model

optimizer = JSSPOptimalSolver()

optimizer.set_instance(instance)

horizon = sum(
    duration
    for job in instance
    for _, duration in job
)


# 3. Define experiment configurations

experiments = [
    {
        "name": "default",
        "time_limit": 5,
        "presolve": True,
        "max_presolve_iterations": None,
    },
    {
        "name": "limited_presolve",
        "time_limit": 5,
        "presolve": True,
        "max_presolve_iterations": 1,
    },
    {
        "name": "no_presolve",
        "time_limit": 5,
        "presolve": False,
        "max_presolve_iterations": None,
    },
    {
        "name": "longer_budget",
        "time_limit": 30,
        "presolve": True,
        "max_presolve_iterations": None,
    },
]


# 4. Execute experiments

results = []

for config in experiments:

    print("\n" + "=" * 70)
    print("Experiment:", config["name"])
    print("=" * 70)

    # Build a fresh optimization model

    model, start_times, makespan = (
        optimizer._build_model(horizon)
    )

    # Configure the solver

    solver = cp_model.CpSolver()

    solver.parameters.max_time_in_seconds = (
        config["time_limit"]
    )

    solver.parameters.cp_model_presolve = (
        config["presolve"]
    )

    solver.parameters.num_search_workers = 16

    solver.parameters.random_seed = 42

    solver.parameters.log_search_progress = True

    if config["max_presolve_iterations"] is not None:

        solver.parameters.max_presolve_iterations = (
            config["max_presolve_iterations"]
        )

    # Solve the model

    start_time = perf_counter()

    status = solver.Solve(model)

    runtime = perf_counter() - start_time

    status_name = solver.StatusName(status)

    # Initialize result values

    objective = None
    valid = False
    complete = False

    # Extract the schedule if a solution exists

    if status in (
        cp_model.OPTIMAL,
        cp_model.FEASIBLE
    ):

        schedule = optimizer._extract_solution(
            solver,
            start_times
        )

        objective = schedule.get_makespan()

        complete = schedule.is_complete()

        valid, violations = (
            schedule.validate_schedule()
        )

        print("Violations:", violations)

    # Store experiment results

    result = {
        "experiment": config["name"],
        "time_limit": config["time_limit"],
        "runtime": runtime,
        "status": status_name,
        "makespan": objective,
        "best_bound": solver.BestObjectiveBound(),
        "branches": solver.NumBranches(),
        "conflicts": solver.NumConflicts(),
        "complete": complete,
        "valid": valid,
    }

    results.append(result)

    print("\n=== Experiment Result ===")

    for key, value in result.items():

        print(f"{key}: {value}")


# 5. Print comparison table

print("\n=== CP-SAT Diagnostic Summary ===")

print(
    f"{'Experiment':<22}"
    f"{'Limit(s)':>10}"
    f"{'Runtime(s)':>12}"
    f"{'Makespan':>12}"
    f"{'Branches':>12}"
    f"{'Status':>12}"
)

print("-" * 80)

for result in results:

    makespan_text = (
        str(result["makespan"])
        if result["makespan"] is not None
        else "N/A"
    )

    print(
        f"{result['experiment']:<22}"
        f"{result['time_limit']:>10}"
        f"{result['runtime']:>12.3f}"
        f"{makespan_text:>12}"
        f"{result['branches']:>12}"
        f"{result['status']:>12}"
    )