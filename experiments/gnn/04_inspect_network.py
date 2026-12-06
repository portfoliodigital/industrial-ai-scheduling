import torch

from pathlib import Path

from jssp_core.instances.jssp import (
    get_ft06_instance,
)

from jssp_gnn.solver import GnnMatrixSolver

from jssp_gnn.modules.graph_matrix import (
    SB3LikeActorMatrix,
)

from jssp_gnn.utils.tensor_ops import (
    concat_node_graph_features,
)

from torchrl.envs.utils import (
    ExplorationType,
    set_exploration_type,
)


# ==================================================
# 1. Configure model paths
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PACKAGE = (
    PROJECT_ROOT
    / "external"
    / "unified-graph-rl-jssp"
    / "examples"
    / "20x20_model.tar.gz"
)

torch.set_printoptions(
    precision=6,
    sci_mode=False,
    linewidth=120,
)


# ==================================================
# 2. Initialize the solver
# ==================================================

solver = GnnMatrixSolver.from_package(
    str(MODEL_PACKAGE),
    device="cpu",
)

instance = get_ft06_instance()

print("\n=== Solver Initialization ===")

print("Solver:", type(solver).__name__)

print("Device:", solver.device)

print("Checkpoint:", solver.model_path)

print(
    "Policy initialized:",
    solver.policy_module is not None
)


# ==================================================
# 3. Build the original inference environment
# ==================================================

env = solver._create_not_random_env(instance)

td = env.reset()

print("\n=== Initial TensorDict ===")

print(td)

node_feats = td["observation", "node_feats"]

edge_index = td["observation", "edge_index"]

mask = td["mask"]

print("\n=== Input Tensor Shapes ===")

print("Node features:", node_feats.shape)

print("Edge index:", edge_index.shape)

print("Action mask:", mask.shape)

print("Node features dtype:", node_feats.dtype)

print("Edge index dtype:", edge_index.dtype)

print("Mask dtype:", mask.dtype)


# ==================================================
# 4. Load the original pretrained policy
# ==================================================

solver._load_model(env)

policy = solver.policy_module

print("\n=== Pretrained Policy ===")

print(policy)

print("Training mode:", policy.training)


# ==================================================
# 5. Locate the actor network
# ==================================================

actor = next(
    module
    for module in policy.modules()
    if isinstance(
        module,
        SB3LikeActorMatrix
    )
)

extractor = actor.shared_extractor

gnn = extractor.gnn

actor_head = actor.policy_head

print("\n=== Network Components ===")

print("Actor:", type(actor).__name__)

print("Extractor:", type(extractor).__name__)

print("GIN:", type(gnn).__name__)

print("GIN layers:", len(gnn.convs))

print("Hidden dimension:", extractor.hidden_dim)

print("Actor forward type:", actor.forward_type)

print("\n=== GIN Architecture ===")

print(gnn)

print("\n=== Actor Head ===")

print(actor_head)


# ==================================================
# 6. Inspect model parameters
# ==================================================

print("\n=== Trainable Parameters ===")

total_params = 0

for name, param in policy.named_parameters():

    count = param.numel()

    if param.requires_grad:

        total_params += count

    print(
        f"{name:<75}"
        f"{str(tuple(param.shape)):>18}"
        f"{count:>10}"
    )

print("\nTotal trainable parameters:", total_params)


# ==================================================
# 7. Summarize component parameter counts
# ==================================================

def count_parameters(module):

    return sum(
        p.numel()
        for p in module.parameters()
        if p.requires_grad
    )


print("\n=== Component Parameters ===")

for index, conv in enumerate(gnn.convs):

    print(
        f"GIN layer {index + 1}:",
        count_parameters(conv)
    )

print("GIN total:", count_parameters(gnn))

print("Actor head:", count_parameters(actor_head))

print("Policy total:", count_parameters(policy))


# ==================================================
# 8. Inspect GIN message passing
# ==================================================

print("\n=== GIN Forward Pass ===")

with torch.no_grad():

    x = node_feats

    print("Initial shape:", x.shape)

    for index, conv in enumerate(gnn.convs):

        x = conv(x, edge_index)

        print(
            f"\nGIN Layer {index + 1}"
        )

        print("Output shape:", x.shape)

        print("Minimum:", x.min().item())

        print("Maximum:", x.max().item())

        print("Mean:", x.mean().item())

        print("Node 0, first 8 features:")

        print(x[0, :8])

        print("Node 38, first 8 features:")

        print(x[38, :8])

    manual_embeddings = x


# ==================================================
# 9. Inspect global graph pooling
# ==================================================

with torch.no_grad():

    (
        node_embeddings,
        graph_embedding,
        batch_indices,
    ) = extractor(
        node_feats,
        edge_index,
    )

    manual_graph_embedding = (
        node_embeddings.mean(dim=0)
    )

print("\n=== Graph Embeddings ===")

print(
    "Node embeddings shape:",
    node_embeddings.shape
)

print(
    "Graph embedding shape:",
    graph_embedding.shape
)

print(
    "Batch indices shape:",
    batch_indices.shape
)

print("First 8 global features:")

print(graph_embedding[:8])

print(
    "GIN output matches:",
    torch.allclose(
        manual_embeddings,
        node_embeddings,
        atol=1e-6,
    )
)

print(
    "Mean pooling matches:",
    torch.allclose(
        manual_graph_embedding,
        graph_embedding,
        atol=1e-6,
    )
)


# ==================================================
# 10. Construct actor input
# ==================================================

num_operations = mask.shape[-1]

operation_embeddings = (
    node_embeddings[:num_operations]
)

actor_input = concat_node_graph_features(
    operation_embeddings,
    graph_embedding,
)

print("\n=== Actor Input ===")

print(
    "Operation embeddings:",
    operation_embeddings.shape
)

print("Actor input shape:", actor_input.shape)

print("Operation 0, first 8 local features:")

print(actor_input[0, :8])

print("Operation 0, first 8 global features:")

print(actor_input[0, 64:72])


# ==================================================
# 11. Inspect individual actor layers
# ==================================================

print("\n=== Actor Forward Pass ===")

with torch.no_grad():

    x = actor_input

    for index, layer in enumerate(
        actor_head.actor_policy_head
    ):

        x = layer(x)

        print(
            f"Layer {index}: "
            f"{type(layer).__name__} "
            f"-> {tuple(x.shape)}"
        )

    manual_logits = x.squeeze(-1)

print("\nAll action logits:")

print(manual_logits)


# ==================================================
# 12. Apply the action mask
# ==================================================

masked_logits = manual_logits.masked_fill(
    ~mask,
    float("-inf")
)

probabilities = torch.softmax(
    masked_logits,
    dim=-1,
)

valid_actions = torch.where(mask)[0]

print("\n=== Valid Action Probabilities ===")

print(
    f"{'Action':>8}"
    f"{'Job':>8}"
    f"{'Operation':>12}"
    f"{'Logit':>14}"
    f"{'Probability':>14}"
)

for action in valid_actions:

    action_id = int(action.item())

    job_id = action_id // 6

    op_id = action_id % 6

    print(
        f"{action_id:>8}"
        f"{job_id:>8}"
        f"{op_id:>12}"
        f"{manual_logits[action_id].item():>14.6f}"
        f"{probabilities[action_id].item():>14.6f}"
    )

print(
    "Sum of probabilities:",
    probabilities.sum().item()
)

print(
    "Invalid probability sum:",
    probabilities[~mask].sum().item()
)

manual_action = int(
    probabilities.argmax().item()
)

print("Manual greedy action:", manual_action)


# ==================================================
# 13. Compare with the original policy
# ==================================================

with (
    torch.no_grad(),
    set_exploration_type(
        ExplorationType.DETERMINISTIC
    )
):

    policy_output = policy(td.clone())

official_logits = policy_output["logits"]

official_action = int(
    policy_output["action"].item()
)

print("\n=== Original Policy Verification ===")

print("Official logits shape:", official_logits.shape)

print("Official selected action:", official_action)

print("Manual selected action:", manual_action)

print(
    "Logits match:",
    torch.allclose(
        manual_logits,
        official_logits,
        atol=1e-5,
    )
)

print(
    "Actions match:",
    official_action == manual_action
)


# ==================================================
# 14. Finish inspection
# ==================================================

env.close()

print("\nNetwork inspection completed.")