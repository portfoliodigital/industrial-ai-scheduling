from pathlib import Path
from collections import Counter

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from jssp_core.instances.jssp import get_ft06_instance
from jssp_core.schedule.jssp import Schedule
from jssp_core.observation_providers.jssp import (
    get_observation_provider,
)


# ==================================================
# 1. Configure output paths
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FIGURE_DIR = PROJECT_ROOT / "figures" / "gnn"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. Create the original observation
# ==================================================

instance = get_ft06_instance()

schedule = Schedule(instance)

provider = get_observation_provider(
    name="lb_bipartite_non_overlapping_gnn",
    schedule=schedule,
    normalize="operation",
    self_loop=False,
    observation_type="graph_matrix",
)

observation = provider.get_observation(schedule)

node_feats = observation["node_feats"]

edge_index = observation["edge_index"]

num_nodes = node_feats.shape[0]

num_ops = schedule.num_operations

num_machines = schedule.num_machines

machine_offset = provider.machine_offset


# ==================================================
# 3. Inspect the edge index
# ==================================================

print("\n=== Edge Index ===")

print("Shape:", edge_index.shape)

print("Number of nodes:", num_nodes)

print("Number of edges:", edge_index.shape[1])

print("Source nodes:")

print(edge_index[0])

print("Destination nodes:")

print(edge_index[1])


# ==================================================
# 4. Create node labels
# ==================================================

node_labels = {}

for (job_id, op_id), node_id in provider.op_node_id.items():

    node_labels[node_id] = f"J{job_id}O{op_id}"

for machine_id in range(num_machines):

    node_id = machine_offset + machine_id

    node_labels[node_id] = f"M{machine_id}"


# ==================================================
# 5. Classify graph edges
# ==================================================

precedence_edges = []

op_to_machine_edges = []

machine_to_op_edges = []

self_loops = []

other_edges = []

print("\n=== Detailed Edge List ===")

for src, dst in edge_index.T:

    src = int(src)

    dst = int(dst)

    if src == dst:

        edge_type = "self_loop"

        self_loops.append((src, dst))

    elif src < num_ops and dst < num_ops:

        edge_type = "precedence"

        precedence_edges.append((src, dst))

    elif src < num_ops and dst >= machine_offset:

        edge_type = "operation_to_machine"

        op_to_machine_edges.append((src, dst))

    elif src >= machine_offset and dst < num_ops:

        edge_type = "machine_to_operation"

        machine_to_op_edges.append((src, dst))

    else:

        edge_type = "other"

        other_edges.append((src, dst))

    print(
        f"{src:>3} ({node_labels[src]:>5}) "
        f"-> {dst:>3} ({node_labels[dst]:>5}) "
        f"| {edge_type}"
    )


# ==================================================
# 6. Summarize edge categories
# ==================================================

print("\n=== Edge Summary ===")

print("Precedence:", len(precedence_edges))

print("Operation to machine:", len(op_to_machine_edges))

print("Machine to operation:", len(machine_to_op_edges))

print("Self loops:", len(self_loops))

print("Other edges:", len(other_edges))

print("Total:", edge_index.shape[1])

edge_tuples = [
    (int(src), int(dst))
    for src, dst in edge_index.T
]

edge_counts = Counter(edge_tuples)

duplicate_edges = [
    edge
    for edge, count in edge_counts.items()
    if count > 1
]

print("Duplicate edges:", duplicate_edges)


# ==================================================
# 7. Build a directed NetworkX graph
# ==================================================

graph = nx.DiGraph()

graph.add_nodes_from(range(num_nodes))

graph.add_edges_from(edge_tuples)

print("\n=== NetworkX Graph ===")

print("Graph type:", type(graph).__name__)

print("Nodes:", graph.number_of_nodes())

print("Edges:", graph.number_of_edges())

print("Directed:", graph.is_directed())

print(
    "Weakly connected:",
    nx.is_weakly_connected(graph)
)


# ==================================================
# 8. Inspect machine neighborhoods
# ==================================================

print("\n=== Machine Neighborhoods ===")

for machine_id in range(num_machines):

    node_id = machine_offset + machine_id

    predecessors = list(graph.predecessors(node_id))

    successors = list(graph.successors(node_id))

    print(f"\nMachine {machine_id}, Node {node_id}")

    print(
        "Incoming:",
        [node_labels[n] for n in predecessors]
    )

    print(
        "Outgoing:",
        [node_labels[n] for n in successors]
    )

    print("In-degree:", graph.in_degree(node_id))

    print("Out-degree:", graph.out_degree(node_id))


# ==================================================
# 9. Inspect two-hop information paths
# ==================================================

print("\n=== Two-Hop Information Paths ===")

source = provider.op_node_id[(0, 0)]

target = provider.op_node_id[(2, 0)]

path = nx.shortest_path(
    graph,
    source=source,
    target=target,
)

print("Source:", node_labels[source])

print("Target:", node_labels[target])

print("Node path:", path)

print(
    "Label path:",
    " -> ".join(node_labels[node] for node in path)
)

print("Path length:", len(path) - 1)


# ==================================================
# 10. Plot the complete unified graph
# ==================================================

positions = {}

for (job_id, op_id), node_id in provider.op_node_id.items():

    positions[node_id] = (
        op_id * 2.0,
        -job_id * 1.5
    )

for machine_id in range(num_machines):

    positions[machine_offset + machine_id] = (
        machine_id * 2.0,
        -10.0
    )

fig, ax = plt.subplots(figsize=(16, 11))

nx.draw_networkx_nodes(
    graph,
    positions,
    nodelist=list(range(num_ops)),
    node_color="steelblue",
    node_size=950,
    ax=ax,
)

nx.draw_networkx_nodes(
    graph,
    positions,
    nodelist=list(range(machine_offset, num_nodes)),
    node_color="seagreen",
    node_size=1400,
    ax=ax,
)

nx.draw_networkx_edges(
    graph,
    positions,
    edgelist=precedence_edges,
    edge_color="black",
    width=1.8,
    arrows=True,
    arrowsize=15,
    ax=ax,
)

nx.draw_networkx_edges(
    graph,
    positions,
    edgelist=op_to_machine_edges,
    edge_color="gray",
    alpha=0.25,
    arrows=False,
    ax=ax,
)

nx.draw_networkx_labels(
    graph,
    positions,
    labels=node_labels,
    font_color="white",
    font_size=9,
    ax=ax,
)

ax.set_title(
    "FT06 Unified Operation-Machine Graph"
)

ax.axis("off")

fig.tight_layout()

output_path = FIGURE_DIR / "ft06_unified_graph.png"

fig.savefig(output_path, dpi=200)

plt.close(fig)

print("\nGraph saved:", output_path)


# ==================================================
# 11. Plot the Machine 2 neighborhood
# ==================================================

machine_id = 2

center_node = machine_offset + machine_id

neighbors = list(graph.successors(center_node))

local_nodes = [center_node] + neighbors

local_graph = graph.subgraph(local_nodes).copy()

local_positions = {
    center_node: (0.0, 0.0)
}

for i, node in enumerate(neighbors):

    angle = 2 * np.pi * i / len(neighbors)

    local_positions[node] = (
        np.cos(angle),
        np.sin(angle)
    )

fig, ax = plt.subplots(figsize=(8, 8))

nx.draw_networkx_nodes(
    local_graph,
    local_positions,
    nodelist=neighbors,
    node_color="steelblue",
    node_size=1500,
    ax=ax,
)

nx.draw_networkx_nodes(
    local_graph,
    local_positions,
    nodelist=[center_node],
    node_color="seagreen",
    node_size=2200,
    ax=ax,
)

nx.draw_networkx_edges(
    local_graph,
    local_positions,
    arrows=True,
    arrowsize=18,
    connectionstyle="arc3,rad=0.08",
    node_size=1800,
    ax=ax,
)

nx.draw_networkx_labels(
    local_graph,
    local_positions,
    labels={
        node: node_labels[node]
        for node in local_nodes
    },
    font_color="white",
    ax=ax,
)

ax.set_title("FT06 — Machine 2 Resource Neighborhood")

ax.axis("off")

fig.tight_layout()

output_path = (
    FIGURE_DIR
    / "ft06_machine_2_neighborhood.png"
)

fig.savefig(output_path, dpi=200)

plt.close(fig)

print("Machine graph saved:", output_path)


# ==================================================
# 12. Analyze theoretical graph scalability
# ==================================================

print("\n=== Graph Scalability ===")

sizes = [
    (6, 6),
    (10, 10),
    (15, 15),
    (20, 20),
    (30, 20),
    (50, 50),
]

print(
    f"{'Jobs':>6}"
    f"{'Machines':>10}"
    f"{'Operations':>13}"
    f"{'Traditional':>14}"
    f"{'Unified':>12}"
    f"{'Reduction':>12}"
)

for jobs, machines in sizes:

    operations = jobs * machines

    precedence = jobs * (machines - 1)

    traditional = (
        machines * jobs * (jobs - 1)
        + precedence
    )

    unified = (
        2 * operations
        + precedence
    )

    reduction = (
        1 - unified / traditional
    ) * 100

    print(
        f"{jobs:>6}"
        f"{machines:>10}"
        f"{operations:>13}"
        f"{traditional:>14}"
        f"{unified:>12}"
        f"{reduction:>11.2f}%"
    )

print("\nGraph inspection completed.")