
from pprint import pprint

from jssp_core.instances.jssp import (
    get_ft06_instance,
    get_instance_info,
    validate_instance,
)


# Step 1: Load the original FT06 instance
instance = get_ft06_instance()


# Step 2: Inspect the instance object
print("\n=== Instance Object ===")

print("Type:", type(instance))

print("Is list:", isinstance(instance, list))

print(instance)


# Step 3: Validate the instance
is_valid, issues = validate_instance(instance)

print("\n=== Instance Validation ===")

print("Valid:", is_valid)
print("Issues:", issues)


# Step 4: Inspect basic instance information
print("\n=== Instance Information ===")

info = get_instance_info(instance)

pprint(info)

print("Lower bound:", instance.get_lower_bound())

print("Instance hash:", instance.get_hash())


# Step 5: Inspect an individual job
job_id = 0

job = instance[job_id]

print("\n=== Job 0 ===")

print("Type:", type(job))
print("Operations:", job)

for op_id, operation in enumerate(job):

    machine, duration = operation

    print(
        f"Operation {op_id}: "
        f"Machine {machine}, "
        f"Duration {duration}"
    )


# Step 6: Calculate job workloads
print("\n=== Job Workloads ===")

job_workloads = []

for job_id, job in enumerate(instance):

    workload = sum(
        duration for machine, duration in job
    )

    job_workloads.append(workload)

    print(f"Job {job_id}: {workload}")


# Step 7: Calculate machine workloads
print("\n=== Machine Workloads ===")

machine_workloads = [0] * instance.num_machines()

for job in instance:

    for machine, duration in job:

        machine_workloads[machine] += duration

for machine_id, workload in enumerate(machine_workloads):

    print(f"Machine {machine_id}: {workload}")


# Step 8: Verify the theoretical lower bound
print("\n=== Lower Bound Verification ===")

job_lower_bound = max(job_workloads)

machine_lower_bound = max(machine_workloads)

lower_bound = max(
    job_lower_bound,
    machine_lower_bound
)

print("Job lower bound:", job_lower_bound)

print("Machine lower bound:", machine_lower_bound)

print("Calculated lower bound:", lower_bound)

print("Original lower bound:", instance.get_lower_bound())

assert lower_bound == instance.get_lower_bound()

print("\nLower bound verification passed.")
