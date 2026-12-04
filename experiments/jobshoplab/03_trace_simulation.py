
import csv
from pathlib import Path

from jobshoplab import JobShopLabEnv, load_config

# Define the project root and output directory
project_root = Path(__file__).resolve().parents[2]

output_dir = project_root / "results" / "jobshoplab"
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "ft06_always_accept_trace.csv"

# Load the configuration
config = load_config("getting_started_config")

# Initialize the simulation environment
env = JobShopLabEnv(config=config, seed=42)

# Reset the environment
observation, info = env.reset(seed=42)

# Initialize experiment parameters
max_steps = 10000
total_reward = 0
records = []

terminated = False
truncated = False

# Run the simulation
try:
    for step in range(max_steps):

        # Define the baseline control policy
        action = 1

        # Execute the control action
        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        total_reward += reward

        # Extract production state
        progress = observation["job_progression"]
        completed = sum(progress)

        # Create a simulation record
        record = {
            "step": step + 1,
            "action": action,
            "simulation_time": env.state.state.time.time,
            "normalized_time": float(
                observation["current_time"][0]
            ),
            "completed_operations": completed,
            "running_jobs": sum(
                observation["job_running"]
            ),
            "running_machines": sum(
                observation["machine_running"]
            ),
            "reward": float(reward),
            "terminated": terminated,
            "truncated": truncated,
        }

        # Record individual job progression
        for job_id, value in enumerate(progress):
            record[f"job_{job_id}_progress"] = value

        records.append(record)

        # Display simulation progress
        print(
            f"Step: {step + 1:3d} | "
            f"Time: {record['simulation_time']} | "
            f"Completed: {completed}/36"
        )

        if terminated or truncated:
            break

    # Export simulation records
    if records:
        with output_file.open("w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=records[0].keys()
            )

            writer.writeheader()
            writer.writerows(records)

    # Print experiment results
    print("\n=== Experiment Results ===")
    print("Policy: Always Accept")
    print("Total steps:", len(records))
    print("Total reward:", total_reward)
    print("Makespan:", info.get("makespan"))
    print("Terminated:", terminated)
    print("Truncated:", truncated)
    print("CSV file:", output_file)

finally:
    # Release simulation resources
    env.close()
