import numpy as np

from jssp_core.instances.jssp import get_ft06_instance

from jssp_core.schedule.jssp import Schedule

from jssp_core.observation_providers.jssp import (
    get_observation_provider,
)


# ==================================================
# 1. Configure NumPy output
# ==================================================

np.set_printoptions(
    precision=6,
    suppress=True,
    linewidth=120,
)


# ==================================================
# 2. Create the FT06 instance and schedule
# ==================================================

instance = get_ft06_instance()

schedule = Schedule(instance)

print("\n=== Initial Schedule ===")

print("Number of jobs:", schedule.num_jobs)

print("Number of machines:", schedule.num_machines)

print("Number of operations:", schedule.num_operations)

print("Scheduled operations:", schedule.scheduled)

print("Job next operations:", schedule.job_next_op)

print("Job ready times:", schedule.job_ready_time)

print("Machine ready times:", dict(schedule.machine_ready_time))


# ==================================================
# 3. Initialize the original observation provider
# ==================================================

provider = get_observation_provider(
    name="lb_bipartite_non_overlapping_gnn",
    schedule=schedule,
    normalize="operation",
    self_loop=False,
    observation_type="graph_matrix",
)

print("\n=== Observation Provider ===")

print("Provider class:", type(provider).__name__)

print("Provider name:", provider.name)

print("Observation type:", provider.observation_type)

print("Number of operation nodes:", provider.num_ops)

print("Number of machine nodes:", provider.num_machines)

print("Maximum nodes:", provider.max_nodes)

print("Maximum edges:", provider.max_edges)

print("Node feature dimension:", provider.num_node_features)

print("Machine node offset:", provider.machine_offset)

print("Normalization:", provider.normalize)


# ==================================================
# 4. Generate the initial observation
# ==================================================

observation = provider.get_observation(schedule)

node_feats = observation["node_feats"]

edge_index = observation["edge_index"]

print("\n=== Observation ===")

print("Observation type:", type(observation))

print("Observation keys:", list(observation.keys()))

print("Node features shape:", node_feats.shape)

print("Node features dtype:", node_feats.dtype)

print("Edge index shape:", edge_index.shape)

print("Edge index dtype:", edge_index.dtype)


# ==================================================
# 5. Inspect operation node features
# ==================================================

print("\n=== Operation Node Features ===")

print(
    f"{'Node':>5}"
    f"{'Job':>5}"
    f"{'Op':>5}"
    f"{'Machine':>9}"
    f"{'Duration':>10}"
    f"{'LB Norm':>12}"
    f"{'Scheduled':>12}"
    f"{'Progress':>10}"
    f"{'Op Flag':>10}"
    f"{'Mach Flag':>10}"
)

for (job_id, op_id), node_id in provider.op_node_id.items():

    machine_id, duration = instance[job_id][op_id]

    features = node_feats[node_id]

    print(
        f"{node_id:>5}"
        f"{job_id:>5}"
        f"{op_id:>5}"
        f"{machine_id:>9}"
        f"{duration:>10}"
        + "".join(
            f"{value:>10.6f}"
            for value in features
        )
    )


# ==================================================
# 6. Inspect machine node features
# ==================================================

print("\n=== Machine Node Features ===")

for machine_id in range(schedule.num_machines):

    node_id = provider.machine_offset + machine_id

    features = node_feats[node_id]

    print(
        f"Machine {machine_id}, "
        f"Node {node_id}: "
        f"{features}"
    )


# ==================================================
# 7. Inspect original operation lower bounds
# ==================================================

print("\n=== Operation Lower Bounds ===")

lower_bounds = schedule.get_operation_lower_bounds()

for job_id in range(schedule.num_jobs):

    job_lower_bounds = [
        lower_bounds[(job_id, op_id)]
        for op_id in range(len(instance[job_id]))
    ]

    print(
        f"Job {job_id}:",
        job_lower_bounds
    )

print("Maximum operation lower bound:", max(lower_bounds.values()))


# ==================================================
# 8. Inspect the initial action mask
# ==================================================

print("\n=== Initial Action Mask ===")

initial_mask = np.asarray(
    schedule.get_valid_operation_mask(),
    dtype=bool
)

print("Mask shape:", initial_mask.shape)

print("Action mask:", initial_mask.astype(int))

valid_indices = np.flatnonzero(initial_mask)

print("Valid operation indices:", valid_indices)

print("Number of valid actions:", len(valid_indices))

for action in valid_indices:

    job_id, op_id = schedule.flat_index_to_job_op(
        int(action)
    )

    print(
        f"Action {action}: "
        f"Job {job_id}, Operation {op_id}"
    )


# ==================================================
# 9. Save the initial observation
# ==================================================

initial_features = node_feats.copy()

initial_edges = edge_index.copy()

initial_lower_bounds = lower_bounds.copy()


# ==================================================
# 10. Execute one scheduling decision
# ==================================================

print("\n=== Execute Scheduling Decision ===")

selected_job = 0

selected_operation = schedule.get_next_operation_info(
    selected_job
)

print("Selected job:", selected_job)

print("Selected operation:", selected_operation)

success = schedule.schedule_job(selected_job)

print("Scheduling successful:", success)

print("Scheduled operations:", schedule.scheduled)

print("Job next operations:", schedule.job_next_op)

print("Job ready times:", schedule.job_ready_time)

print("Machine ready times:", dict(schedule.machine_ready_time))

print("Partial makespan:", schedule.get_makespan())


# ==================================================
# 11. Generate the updated observation
# ==================================================

updated_observation = provider.get_observation(schedule)

updated_features = updated_observation["node_feats"]

updated_edges = updated_observation["edge_index"]

updated_lower_bounds = schedule.get_operation_lower_bounds()

updated_mask = np.asarray(
    schedule.get_valid_operation_mask(),
    dtype=bool
)

print("\n=== Updated Observation ===")

print("Node feature shape:", updated_features.shape)

print("Edge index shape:", updated_edges.shape)

print("Updated action mask:", updated_mask.astype(int))

print("Valid operation indices:", np.flatnonzero(updated_mask))


# ==================================================
# 12. Compare observations before and after the action
# ==================================================

print("\n=== Observation Comparison ===")

changed_nodes = np.flatnonzero(
    np.any(
        ~np.isclose(
            initial_features,
            updated_features
        ),
        axis=1
    )
)

print("Changed nodes:", changed_nodes)

print("Number of changed nodes:", len(changed_nodes))

for node_id in changed_nodes:

    print(f"\nNode {node_id}")

    print("Before:", initial_features[node_id])

    print("After: ", updated_features[node_id])

    print(
        "Difference:",
        updated_features[node_id]
        - initial_features[node_id]
    )


# ==================================================
# 13. Compare operation lower bounds
# ==================================================

print("\n=== Lower Bound Changes ===")

for operation, previous_lb in initial_lower_bounds.items():

    current_lb = updated_lower_bounds[operation]

    if not np.isclose(previous_lb, current_lb):

        print(
            f"Operation {operation}: "
            f"{previous_lb} -> {current_lb}"
        )


# ==================================================
# 14. Check graph topology and action mask changes
# ==================================================

print("\n=== Structural Changes ===")

print(
    "Graph topology unchanged:",
    np.array_equal(
        initial_edges,
        updated_edges
    )
)

print(
    "Action mask unchanged:",
    np.array_equal(
        initial_mask,
        updated_mask
    )
)

print("\nObservation inspection completed.")