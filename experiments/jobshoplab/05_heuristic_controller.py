
import os
from pathlib import Path
from pprint import pprint

from jobshoplab import JobShopLabEnv, load_config


# ==================================================
# Step 1: Configure project paths
# ==================================================

project_root = Path(__file__).resolve().parents[2]

jobshoplab_root = project_root / "external" / "jobshoplab"

# Set the working directory for JobShopLab
os.chdir(jobshoplab_root)

print("\n=== Project Paths ===")
print("Project root:", project_root)
print("JobShopLab root:", jobshoplab_root)
print("Working directory:", Path.cwd())


# ==================================================
# Step 2: Initialize the simulation environment
# ==================================================

config = load_config("getting_started_config")

env = JobShopLabEnv(config=config, seed=42)

observation, info = env.reset(seed=42)


try:

    # ==============================================
    # Step 3: Inspect the initial production state
    # ==============================================

    print("\n=== Initial Production State ===")

    print("Simulation time:", env.state.state.time.time)

    print("Job running:", observation["job_running"])

    print("Machine running:", observation["machine_running"])

    print("Job progression:", observation["job_progression"])

    print("Current transition:", observation["current_transition"])


    # ==============================================
    # Step 4: Inspect initial candidate transitions
    # ==============================================

    transitions = env.state.possible_transitions

    print("\n=== Initial Candidate Transitions ===")

    print("Number of candidates:", len(transitions))

    for index, transition in enumerate(transitions):

        print(f"\nCandidate {index}")

        print("Type:", type(transition))

        pprint(transition)


    # ==============================================
    # Step 5: Reject the current candidate
    # ==============================================

    action = 0

    print("\n=== Execute Action 0 ===")

    print("Action:", action)

    observation, reward, terminated, truncated, info = (
        env.step(action)
    )


    # ==============================================
    # Step 6: Inspect the updated production state
    # ==============================================

    print("\n=== Updated Production State ===")

    print("Simulation time:", env.state.state.time.time)

    print("Job running:", observation["job_running"])

    print("Machine running:", observation["machine_running"])

    print("Job progression:", observation["job_progression"])

    print("Current transition:", observation["current_transition"])

    print("Reward:", reward)

    print("Terminated:", terminated)

    print("Truncated:", truncated)

    print("\n=== Step Information ===")

    pprint(info)


    # ==============================================
    # Step 7: Inspect updated candidate transitions
    # ==============================================

    if not terminated and not truncated:

        transitions = env.state.possible_transitions

        print("\n=== Updated Candidate Transitions ===")

        print("Number of candidates:", len(transitions))

        for index, transition in enumerate(transitions):

            print(f"\nCandidate {index}")

            pprint(transition)


finally:

    # ==============================================
    # Step 8: Release simulation resources
    # ==============================================

    env.close()

    print("\nEnvironment closed.")
