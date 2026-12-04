
from jobshoplab import JobShopLabEnv, load_config

# Load configuration
config = load_config("getting_started_config")

# Initialize environment
env = JobShopLabEnv(config=config, seed=42)

# Reset environment
observation, info = env.reset(seed=42)

# Initialize simulation parameters
max_steps = 10000
total_reward = 0
terminated = False
truncated = False

# Run the simulation loop
for step in range(max_steps):

    # Always accept the candidate transition
    action = 1

    # Execute the action
    observation, reward, terminated, truncated, info = (
        env.step(action)
    )

    # Accumulate reward
    total_reward += reward

    # Print the current production state
    print(
        f"Step: {step + 1:3d} | "
        f"Time: {observation['current_time'][0]:.4f} | "
        f"Progress: {observation['job_progression']} | "
        f"Reward: {reward:.4f}"
    )

    # Check termination conditions
    if terminated or truncated:
        break

else:
    print("Maximum step limit reached.")

# Print final simulation results
print("\n=== Simulation Results ===")
print("Total steps:", step + 1)
print("Total reward:", total_reward)
print("Terminated:", terminated)
print("Truncated:", truncated)
print("Makespan:", info.get("makespan"))
print("Final job progression:", observation["job_progression"])

# Release resources
env.close()
