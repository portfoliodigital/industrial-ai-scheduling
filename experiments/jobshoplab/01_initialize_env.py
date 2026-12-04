from pathlib import Path
from jobshoplab import JobShopLabEnv, load_config

# step 1: Define the configuration path
config_path = Path(
    "data/config/getting_started_config.yaml"
)

# step 2: Load the configuration
config = load_config(config_path = config_path)

# step 3: Inspect the configuration
print("Config type: ", type(config))
print("Config title: ", config.title)
print("Instance path: ", config.compiler.spec_repository.dir)

print("Action factory:", config.env.action_factory)
print("Observation factory:", config.env.observation_factory)
print("Reward factory:", config.env.reward_factory)
print("Middleware:", config.env.middleware)

# step 4: Initialize the simulation environment
env = JobShopLabEnv(config = config)

 # Step 5: Inspect the environment
print("Environment type:", type(env))
print("Action space:", env.action_space)
print("Observation space:", env.observation_space)
print("Number of operations:", env.num_operations)
print("Lower bound:", env.lower_bound)

# Step 6: Release resources

env.close()
