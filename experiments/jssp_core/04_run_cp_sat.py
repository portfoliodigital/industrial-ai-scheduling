from pathlib import Path
from time import perf_counter

from ortools.sat.python import cp_model

from jssp_core.instances.jssp import get_ft06_instance
from jssp_core.solver.optimal import JSSPOptimalSolver

from jssp_core.vizualisation import (
    plot_gantt_chart,
    make_gantt_animation,
)

import matplotlib.pyplot as plt


# 1. Load benchmark instance

instance = get_ft06_instance()

known_optimal = 55

print("=== JSSP Instance ===")

print("Number of jobs:", instance.num_jobs())
print("Number of machines:", instance.num_machines())


# 2. Initialize the CP-SAT solver

time_limit = 10

solver = JSSPOptimalSolver(
    time_limit_seconds=time_limit
)

print("\n=== CP-SAT Configuration ===")

print("Solver:", solver.get_name())
print("Time limit:", solver.time_limit_seconds)


# 3. Solve the optimization problem

start_time = perf_counter()

schedule, status = solver.solve_optimal(
    instance=instance,
    time_limit_seconds=time_limit,
    verbose=True
)

runtime = perf_counter() - start_time


# 4. Check solver status

print("\n=== Solver Status ===")

print("Status code:", status)
print("Status name:", solver._get_status_string(status))

if schedule is None:
    raise RuntimeError("No feasible schedule found")

is_optimal = status == cp_model.OPTIMAL

print("Proven optimal:", is_optimal)


# 5. Evaluate the schedule

makespan = schedule.get_makespan()

is_complete = schedule.is_complete()

is_valid, violations = schedule.validate_schedule()

optimality_gap = (
    (makespan - known_optimal)
    / known_optimal
    * 100
)

print("\n=== CP-SAT Results ===")

print("Makespan:", makespan)
print("Known optimal:", known_optimal)
print("Complete:", is_complete)
print("Valid:", is_valid)
print("Violations:", violations)

print(f"Optimality gap: {optimality_gap:.2f}%")
print(f"Runtime: {runtime * 1000:.3f} ms")


# 6. Inspect schedule information

print("\n=== Schedule Information ===")

print("Job next operations:")
print(schedule.job_next_op)

print("Job ready times:")
print(schedule.job_ready_time)

print("Machine ready times:")
print(schedule.machine_ready_time)

print("Action sequence:")
print(schedule.get_action_sequence())

print("Schedule summary:")
print(schedule.get_schedule_summary())


# 7. Configure output directories

project_root = Path(__file__).resolve().parents[2]

output_dir = project_root / "figures" / "jssp_core"

static_dir = output_dir / "static"
animation_dir = output_dir / "animations"

static_dir.mkdir(parents=True, exist_ok=True)
animation_dir.mkdir(parents=True, exist_ok=True)


# 8. Generate static Gantt chart

static_path = static_dir / "ft06_cp_sat_gantt.png"

plot_gantt_chart(
    schedule=schedule,
    show=False,
    path=str(static_path)
)

plt.close("all")

print("\nStatic chart saved:", static_path)


# 9. Generate animated Gantt chart

animation_path = (
    animation_dir / "ft06_cp_sat_animation.gif"
)

animation = make_gantt_animation(
    schedule=schedule,
    interval=300,
    repeat=True,
    show=False,
    save_path=str(animation_path)
)

plt.close("all")

print("Animation saved:", animation_path)