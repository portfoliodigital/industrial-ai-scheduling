from ortools.sat.python import cp_model

from jssp_core.instances.jssp import get_ft06_instance
from jssp_core.solver.optimal import JSSPOptimalSolver


# 1. Load benchmark instance

instance = get_ft06_instance()


# 2. Initialize the original JSSP solver

optimizer = JSSPOptimalSolver(
    time_limit_seconds=10
)

optimizer.set_instance(instance)


# 3. Calculate the scheduling horizon

horizon = sum(
    duration
    for job in instance
    for _, duration in job
)


# 4. Build the original optimization model

model, start_times, makespan = (
    optimizer._build_model(horizon)
)


# 5. Inspect mathematical model

print("\n=== Model Statistics ===")

print(model.ModelStats())


# 6. Configure CP-SAT

solver = cp_model.CpSolver()

solver.parameters.max_time_in_seconds = 10

# Print detailed optimization logs
solver.parameters.log_search_progress = True

# Use a single worker for a clearer search trace
solver.parameters.num_search_workers = 1

solver.parameters.random_seed = 42


# 7. Solve the model

status = solver.Solve(model)


# 8. Inspect optimization statistics

print("\n=== Optimization Statistics ===")

print("Status:", solver.StatusName(status))

print("Lower bound:", solver.BestObjectiveBound())

print("Branches:", solver.NumBranches())

print("Conflicts:", solver.NumConflicts())

print("Wall time:", solver.WallTime())

if status in (
    cp_model.OPTIMAL,
    cp_model.FEASIBLE
):

    print("Objective value:", solver.ObjectiveValue())

    schedule = optimizer._extract_solution(
        solver,
        start_times
    )

    print("Makespan:", schedule.get_makespan())

    print("Validation:", schedule.validate_schedule())


# 9. Print complete solver statistics

print("\n=== Solver Response ===")

print(solver.ResponseStats())