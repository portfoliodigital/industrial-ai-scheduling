
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# Define project paths
project_root = Path(__file__).resolve().parents[2]

input_file = (
    project_root
    / "results"
    / "jobshoplab"
    / "ft06_always_accept_trace.csv"
)

output_dir = project_root / "figures" / "jobshoplab"
output_dir.mkdir(parents=True, exist_ok=True)

# Load simulation data
df = pd.read_csv(input_file)

# Inspect the dataset
print("\n=== Dataset Information ===")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())

# Figure 1: Overall production progress
fig, ax = plt.subplots(figsize=(10, 5))

ax.step(
    df["simulation_time"],
    df["completed_operations"],
    where="post",
    label="Always Accept"
)

ax.set_xlabel("Simulation Time")
ax.set_ylabel("Completed Operations")
ax.set_title("FT06 - Overall Production Progress")
ax.grid(alpha=0.3)
ax.legend()

fig.tight_layout()
fig.savefig(
    output_dir / "production_progress.png",
    dpi=300
)

plt.close(fig)

# Figure 2: Individual job progression
fig, ax = plt.subplots(figsize=(10, 5))

for job_id in range(6):

    column = f"job_{job_id}_progress"

    ax.step(
        df["simulation_time"],
        df[column],
        where="post",
        label=f"Job {job_id}"
    )

ax.set_xlabel("Simulation Time")
ax.set_ylabel("Completed Operations")
ax.set_title("FT06 - Individual Job Progression")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(
    output_dir / "job_progression.png",
    dpi=300
)

plt.close(fig)

# Figure 3: Machine activity
fig, ax = plt.subplots(figsize=(10, 5))

ax.step(
    df["step"],
    df["running_machines"],
    where="post"
)

ax.set_xlabel("Decision Step")
ax.set_ylabel("Number of Running Machines")
ax.set_title("FT06 - Machine Activity at Decision Steps")
ax.set_ylim(0, 6.5)
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(
    output_dir / "machine_activity.png",
    dpi=300
)

plt.close(fig)

# Figure 4: Simulation time progression
fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    df["step"],
    df["simulation_time"],
    marker="o",
    markersize=3
)

ax.set_xlabel("Decision Step")
ax.set_ylabel("Simulation Time")
ax.set_title("FT06 - Event-Driven Time Progression")
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(
    output_dir / "time_progression.png",
    dpi=300
)

plt.close(fig)

# Print summary
print("\n=== Visualization Completed ===")
print("Decision steps:", len(df))
print(
    "Completed operations:",
    df["completed_operations"].iloc[-1]
)
print(
    "Final simulation time:",
    df["simulation_time"].iloc[-1]
)
print("Figures saved to:", output_dir)
