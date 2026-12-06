import tarfile
import json

from pathlib import Path
from time import perf_counter

import torch

from omegaconf import OmegaConf

from jssp_gnn.solver import GnnMatrixSolver


# ==================================================
# 1. Configure project paths
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXTERNAL_ROOT = (
    PROJECT_ROOT
    / "external"
    / "unified-graph-rl-jssp"
)

MODEL_PACKAGE = (
    EXTERNAL_ROOT
    / "examples"
    / "20x20_model.tar.gz"
)


# ==================================================
# 2. Inspect runtime environment
# ==================================================

print("\n=== Runtime Environment ===")

print("PyTorch version:", torch.__version__)

print("CUDA available:", torch.cuda.is_available())

print("PyTorch CPU threads:", torch.get_num_threads())

print(
    "PyTorch inter-op threads:",
    torch.get_num_interop_threads()
)


# ==================================================
# 3. Check model package
# ==================================================

print("\n=== Model Package ===")

if not MODEL_PACKAGE.is_file():

    raise FileNotFoundError(MODEL_PACKAGE)

print("Package name:", MODEL_PACKAGE.name)

print(
    "Package size (KB):",
    MODEL_PACKAGE.stat().st_size / 1024
)


# ==================================================
# 4. Inspect archive contents
# ==================================================

print("\n=== Archive Contents ===")

with tarfile.open(MODEL_PACKAGE, "r:gz") as archive:

    for member in archive.getmembers():

        if member.isfile():

            print(
                member.name,
                f"({member.size} bytes)"
            )


# ==================================================
# 5. Read model manifest
# ==================================================

print("\n=== Model Manifest ===")

with tarfile.open(MODEL_PACKAGE, "r:gz") as archive:

    manifest_member = next(
        member
        for member in archive.getmembers()
        if member.name.endswith("/manifest.json")
    )

    with archive.extractfile(manifest_member) as file:

        manifest = json.load(file)

print(json.dumps(manifest, indent=4))


# ==================================================
# 6. Read model configuration
# ==================================================

print("\n=== Model Configuration ===")

with tarfile.open(MODEL_PACKAGE, "r:gz") as archive:

    config_member = next(
        member
        for member in archive.getmembers()
        if member.name.endswith(
            "/artifacts/checkpoints/config.yaml"
        )
    )

    with archive.extractfile(config_member) as file:

        config_text = file.read().decode("utf-8")

cfg = OmegaConf.create(config_text)

print(OmegaConf.to_yaml(cfg, resolve=False))


# ==================================================
# 7. Inspect training environment
# ==================================================

print("\n=== Training Environment ===")

print("Training instance:", cfg.env.instance)

print("Random instance:", cfg.env.random_instance)

print(
    "Instance generator:",
    cfg.env.instance_generator
)

print(
    "Minimum processing time:",
    cfg.env.instance_generator_kwargs.min_duration
)

print(
    "Maximum processing time:",
    cfg.env.instance_generator_kwargs.max_duration
)

print(
    "Observation provider:",
    cfg.env.observation_provider
)

print(
    "Observation type:",
    cfg.env.observation_kwargs.observation_type
)

print(
    "Normalization:",
    cfg.env.observation_kwargs.normalize
)

print(
    "Self loop:",
    cfg.env.observation_kwargs.self_loop
)

print("Action type:", cfg.env.job_selector_type)

print("Reward function:", cfg.env.reward_function)


# ==================================================
# 8. Inspect GNN architecture configuration
# ==================================================

print("\n=== GNN Architecture ===")

print(
    "GIN layers:",
    cfg.gnn_feature_extractor.k_layers
)

print(
    "Hidden dimension:",
    cfg.gnn_feature_extractor.hidden_dim
)


# ==================================================
# 9. Inspect PPO training configuration
# ==================================================

print("\n=== PPO Training Configuration ===")

print("Total frames:", cfg.training.total_frames)

print("Frames per batch:", cfg.training.frames_per_batch)

print("Sub-batch size:", cfg.training.sub_batch_size)

print("Epochs:", cfg.training.num_epochs)

print("Learning rate:", cfg.training.lr)

print("Gamma:", cfg.training.gamma)

print("Lambda:", cfg.training.lmbda)

print("Clip epsilon:", cfg.training.clip_epsilon)

print("Critic coefficient:", cfg.training.critic_coef)

print("Entropy coefficient:", cfg.training.entropy_eps)

print("Action masking:", cfg.training.action_masking)

print("Training device configuration:", cfg.device)


# ==================================================
# 10. Inspect evaluation configuration
# ==================================================

print("\n=== Evaluation Configuration ===")

print("Evaluation type:", cfg.evaluation.type)

print("Evaluation instances:", cfg.evaluation.n_instances)

print("Reference heuristic:", cfg.evaluation.heuristic_name)

print("Evaluation metric:", cfg.evaluation.metric_key)

print("Metric mode:", cfg.evaluation.metric_mode)

print("Save best model:", cfg.evaluation.save_best_model)


# ==================================================
# 11. Initialize the original GNN solver
# ==================================================

print("\n=== Initialize GNN Solver ===")

start = perf_counter()

solver = GnnMatrixSolver.from_package(
    str(MODEL_PACKAGE),
    device="cpu"
)

setup_ms = (perf_counter() - start) * 1000

print("Solver type:", type(solver).__name__)

print(f"Setup time: {setup_ms:.3f} ms")


# ==================================================
# 12. Inspect solver attributes
# ==================================================

print("\n=== Solver Attributes ===")

for name, value in vars(solver).items():

    print(
        f"{name:<30}",
        type(value).__name__
    )


# ==================================================
# 13. Inspect selected solver attributes
# ==================================================

print("\n=== Selected Solver Attributes ===")

attribute_names = [
    "device",
    "model_path",
    "max_steps",
    "action_masking",
    "policy_module",
]

for name in attribute_names:

    if hasattr(solver, name):

        print(
            f"{name}:",
            getattr(solver, name)
        )


# ==================================================
# 14. Finish inspection
# ==================================================

print("\nModel package inspection completed.")