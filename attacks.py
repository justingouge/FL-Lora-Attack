from typing import Mapping
import math
import torch


def sign_flip(
    update: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Negate each LoRA parameter change without modifying the input."""

    return {name: -tensor.detach().clone() for name, tensor in update.items()}


def additive_noise(
    update: Mapping[str, torch.Tensor],
    generator: torch.Generator,
    sigma: float,
) -> dict[str, torch.Tensor]:
    """
    Add independent Gaussian noise to every adapter-update parameter.

    attacked_update = original_update + noise
    noise ~ Normal(0, sigma^2)

    The generator must be a CPU torch.Generator.
    The input update is left unchanged.
    """

    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and non-negative.")

    attacked = {}

    # Sorting gives a consistent order for random-number generation.
    for name in sorted(update):
        tensor = update[name]

        if not tensor.is_floating_point():
            raise TypeError(f"Update tensor {name!r} must be floating point.")

        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"Update tensor {name!r} contains NaN or infinity.")

        # Sample on CPU using a separate attack random-number generator.
        noise = torch.randn(
            tensor.shape,
            generator=generator,
            device="cpu",
            dtype=torch.float32,
        )

        # sigma is the noise standard deviation for each parameter.
        noise = (sigma * noise).to(
            device=tensor.device,
            dtype=tensor.dtype,
        )

        attacked[name] = tensor.detach().clone() + noise

    return attacked
