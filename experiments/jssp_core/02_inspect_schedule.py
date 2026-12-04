
from pprint import pprint

from jssp_core.instances.jssp import get_ft06_instance
from jssp_core.schedule.jssp import Schedule


# ==================================================
# Step 1: Load the FT06 instance
# ==================================================

instance = get_ft06_instance()


# ==================================================
# Step 2: Initialize an empty schedule
# ==================================================

schedule = Schedule(instance)

print("\n=== Initial Schedule ===")

print("Number of jobs:", schedule.num_jobs)
print("Number of machines:", schedule.num_machines)
print("Number of operations:", schedule.num_operations)

print("Scheduled operations:", schedule.scheduled)
print("Next operations:", schedule.job_next_op)
print("Job ready times:", schedule.job_ready_time)

print(
    "Machine ready times:",
    dict(schedule.machine_ready_time)
)

print("Current makespan:", schedule.get_makespan())


# ==================================================
# Step 3: Inspect eligible operations
# ==================================================

print("\n=== Eligible Operations ===")

pprint(schedule.get_eligible_operations())

print("\n=== Operation Mask ===")

print(schedule.get_valid_operation_mask())


# ==================================================
# Step 4: Define manual scheduling decisions
# ==================================================

job_sequence = [0, 0, 2, 1, 0, 2]


# ==================================================
# Step 5: Schedule operations sequentially
# ==================================================

for step, job_id in enumerate(job_sequence):

    print(f"\n=== Decision Step {step + 1} ===")

    # Identify the next operation
    operation = schedule.get_next_operation_info(job_id)

    print("Selected job:", job_id)
    print("Next operation:", operation)

    # Calculate the earliest feasible start time
    start_time = schedule.get_earliest_start_time(
        job_id,
        operation.op_id
    )

    print("Earliest start time:", start_time)
    print("Processing time:", operation.duration)

    print(
        "Expected end time:",
        start_time + operation.duration
    )

    # Execute the scheduling decision
    success = schedule.schedule_job(job_id)

    print("Scheduling successful:", success)

    assert success

    # Inspect the updated schedule state
    print("Job next operations:", schedule.job_next_op)

    print("Job ready times:", schedule.job_ready_time)

    print(
        "Machine ready times:",
        dict(schedule.machine_ready_time)
    )

    print("Current makespan:", schedule.get_makespan())


# ==================================================
# Step 6: Inspect scheduled operations
# ==================================================

print("\n=== Scheduled Operations ===")

for operation in schedule.get_scheduled_operations_list():

    print(operation)


# ==================================================
# Step 7: Evaluate the partial schedule
# ==================================================

print("\n=== Partial Schedule Results ===")

print(
    "Scheduled operations:",
    schedule.get_scheduled_operations_count()
)

print(
    "Remaining operations:",
    schedule.get_remaining_operations_count()
)

print("Current makespan:", schedule.get_makespan())

print("Schedule complete:", schedule.is_complete())


# ==================================================
# Step 8: Inspect remaining eligible operations
# ==================================================

print("\n=== Remaining Eligible Operations ===")

pprint(schedule.get_eligible_operations())

print("\n=== Updated Operation Mask ===")

print(schedule.get_valid_operation_mask())
