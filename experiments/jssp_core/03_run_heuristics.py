from time import perf_counter

from jssp_core.instances.jssp import get_ft06_instance
from jssp_core.solver.heuristics import (
    job_heuristic_factory,
    heuristic_rng,
)


# 1. Load the benchmark instance

instance = get_ft06_instance()

print("=== JSSP Instance ===")
print("Number of jobs:", instance.num_jobs())
print("Number of machines:", instance.num_machines())


# 2. Define benchmark information

optimal_makespan = 55


# 3. Define heuristic solvers

heuristic_names = [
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


# 4. Set the random seed

heuristic_rng.seed(42)


# 5. Run all heuristic solvers

results = []

for name in heuristic_names:

    print(f"\n=== Solver: {name.upper()} ===")

    # Create a heuristic object
    heuristic = job_heuristic_factory(name)

    # Measure computation time
    start_time = perf_counter()

    schedule = heuristic.solve(instance)

    end_time = perf_counter()

    computation_time = end_time - start_time

    # Evaluate the solution
    makespan = schedule.get_makespan()

    is_complete = schedule.is_complete()

    is_valid, violations = schedule.validate_schedule()

    # Calculate the optimality gap
    optimality_gap = (
        (makespan - optimal_makespan)
        / optimal_makespan
        * 100
    )

    # Print the results
    print("Solver:", heuristic)
    print("Makespan:", makespan)
    print("Complete:", is_complete)
    print("Valid:", is_valid)
    print("Violations:", violations)

    print(
        f"Computation time: "
        f"{computation_time * 1000:.3f} ms"
    )

    print(
        f"Optimality gap: "
        f"{optimality_gap:.2f}%"
    )

    # Store benchmark results
    results.append({
        "solver": name,
        "makespan": makespan,
        "gap_percent": optimality_gap,
        "runtime_ms": computation_time * 1000,
        "complete": is_complete,
        "valid": is_valid,
    })


# 6. Sort results by makespan

results.sort(key=lambda x: x["makespan"])


# 7. Print the benchmark summary

print("\n=== Benchmark Summary ===")

print(
    f"{'Solver':<22}"
    f"{'Makespan':>10}"
    f"{'Gap (%)':>12}"
    f"{'Time (ms)':>12}"
    f"{'Valid':>10}"
)

print("-" * 66)

for result in results:

    print(
        f"{result['solver']:<22}"
        f"{result['makespan']:>10.1f}"
        f"{result['gap_percent']:>12.2f}"
        f"{result['runtime_ms']:>12.3f}"
        f"{str(result['valid']):>10}"
    )


# 8. Inspect the best and worst heuristic schedules

for name in ["nondelay_fddmwr", "spt"]:

    heuristic = job_heuristic_factory(name)
    schedule = heuristic.solve(instance)

    print(f"\n=== Detailed Schedule: {name} ===")

    print("Makespan:")
    print(schedule.get_makespan())

    print("\nAction sequence:")
    print(schedule.get_action_sequence())

    print("\nGantt data:")
    print(schedule.get_gantt_data())

    print("\nMachine utilization:")
    print(schedule.get_machine_utilization())

    print("\nSchedule summary:")
    print(schedule.get_schedule_summary())   


# 9. Initialize visualization

from pathlib import Path
import matplotlib.pyplot as plt

from jssp_core.vizualisation import (
    plot_gantt_chart,
    make_gantt_animation,
)

# Define project root
project_root = Path(__file__).resolve().parents[2]

# Define output directories
output_dir = project_root / "figures" / "jssp_core"

static_dir = output_dir / "static"
animation_dir = output_dir / "animations"

# Create output directories
static_dir.mkdir(parents=True, exist_ok=True)
animation_dir.mkdir(parents=True, exist_ok=True)

# Define all tested heuristics
heuristic_names = [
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

# 10. Generate schedules for visualization

schedules = {}

# Reset the random seed for reproducibility
heuristic_rng.seed(42)

for name in heuristic_names:

    heuristic = job_heuristic_factory(name)

    schedule = heuristic.solve(instance)

    schedules[name] = schedule

    print(
        f"{name}: "
        f"Makespan = {schedule.get_makespan()}"
    )


    # 11. Generate static Gantt charts

print("\n=== Generating Static Gantt Charts ===")

for name, schedule in schedules.items():

    output_path = static_dir / f"ft06_{name}_gantt.png"

    # Use the original JSSP visualization function
    plot_gantt_chart(
        schedule=schedule,
        show=False,
        path=str(output_path)
    )

    # Release figure resources
    plt.close("all")

    print(f"Static chart saved: {output_path}")

print("\nAll static Gantt charts completed.")


# 12. Generate animated Gantt charts

print("\n=== Generating Animated Gantt Charts ===")

for name, schedule in schedules.items():

    output_path = animation_dir / f"ft06_{name}_animation.gif"

    print(f"\nGenerating animation: {name}")

    # Use the original JSSP animation function
    gantt_animation = make_gantt_animation(
        schedule=schedule,
        interval=300,
        repeat=True,
        show=False,
        save_path=str(output_path)
    )

    # Check whether the animation was saved
    if output_path.exists():
        print(f"Animation saved: {output_path}")
    else:
        print(f"Warning: Animation was not saved: {name}")

    # Release figure resources
    plt.close("all")

print("\nAll animation export attempts completed.")