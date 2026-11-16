"""Train, save and reload a randomly initialized small-language π0.5 model.

This exercises the real SigLIP/Gemma/flow-matching architecture without base
weights or a tokenizer download. It uses fixed token IDs and synthetic RGB;
it does not validate pretrained fine-tuning or policy performance. The vision
backbone is still full size; the checkpoint is approximately 1.8 GB.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import sys
import time
from pathlib import Path

from finest_runtime import output_root
from .openpi_runtime import vendored_openpi_root, verify_openpi_import


def run_smoke(output: Path, *, threads: int = 4) -> dict:
    import torch

    output = output.expanduser().resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Model smoke outputs must be outside the source checkout")
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(vendored_openpi_root() / "src"))
    verify_openpi_import()
    from openpi.models.model import Observation
    from openpi.models.pi0_config import Pi0Config
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

    torch.manual_seed(42)
    torch.set_num_threads(threads)
    config = Pi0Config(
        dtype="float32", paligemma_variant="dummy", action_expert_variant="dummy",
        action_horizon=10, max_token_len=200, pi05=True,
        discrete_state_input=False, pytorch_compile_mode=None,
    )
    started = time.monotonic()
    model = PI0Pytorch(config)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    keys = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    observation = Observation(
        images={key: torch.zeros((1, 3, 224, 224)) for key in keys},
        image_masks={key: torch.tensor([key != "right_wrist_0_rgb"]) for key in keys},
        state=torch.zeros((1, 32)),
        tokenized_prompt=torch.tensor([[1, 2, 3, 0]]),
        tokenized_prompt_mask=torch.tensor([[True, True, True, False]]),
    )
    actions = torch.zeros((1, 10, 32))
    noise = torch.randn_like(actions)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-5)
    loss = model(observation, actions, noise=noise, time=torch.tensor([0.5])).mean()
    if not torch.isfinite(loss):
        raise AssertionError("Non-finite flow-matching loss")
    loss.backward()
    if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
        raise AssertionError("Non-finite model gradients")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    loss_value = float(loss.detach())
    del loss
    model.eval()
    with torch.no_grad():
        prediction = model.sample_actions("cpu", observation, noise=noise, num_steps=2)
        changed = dataclasses.replace(observation, state=torch.full((1, 32), 1000.))
        comparison = model.sample_actions("cpu", changed, noise=noise, num_steps=2)
        torch.testing.assert_close(prediction, comparison, rtol=0, atol=0)
        if prediction.shape != (1, 10, 32) or not torch.isfinite(prediction).all():
            raise AssertionError("Invalid model action chunk")
    checkpoint = output / "model.pt"
    torch.save({"config": dataclasses.asdict(config), "state_dict": model.state_dict()}, checkpoint)
    del optimizer, model
    gc.collect()
    restored = PI0Pytorch(config)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    restored.load_state_dict(payload["state_dict"], strict=True)
    del payload
    restored.eval()
    with torch.no_grad():
        actual = restored.sample_actions("cpu", observation, noise=noise, num_steps=2)
    torch.testing.assert_close(actual, prediction, rtol=0, atol=0)
    report = {
        "kind": "real_pi05_random_initialization_architecture_smoke",
        "pretrained_baseline": False, "public_training_cli": False,
        "visual_only_state_invariance": True, "loss": loss_value,
        "parameter_count": parameter_count, "shape": list(actual.shape),
        "checkpoint_bytes": checkpoint.stat().st_size, "config": dataclasses.asdict(config),
        "elapsed_s": time.monotonic() - started, "torch": torch.__version__,
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=output_root() / "validation/pi05-architecture")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    print(json.dumps(run_smoke(args.output, threads=args.threads), indent=2))


if __name__ == "__main__":
    main()
