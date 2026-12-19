"""Reference spiking neuron used to test SpikeLens."""

import torch
from torch import nn


class LIF(nn.Module):
    """Leaky integrate-and-fire neuron layer.

    At every timestep the membrane potential leaks, integrates the input,
    and the neuron spikes if the potential reaches the threshold:

        V[t] = beta * V[t-1] + I[t]
        S[t] = 1 if V[t] >= threshold else 0
        V[t] = V[t] - threshold * S[t]        (reset by subtraction)

    Call the module once per timestep. The membrane potential is kept inside
    the module, so you never pass state around yourself. Call
    ``reset_state()`` before each new sequence or batch.

    Day 1 note: the spike is a hard threshold, so gradients do not flow
    through it yet. Surrogate gradients arrive on day 5.

    This neuron is a small reference model, so SpikeLens has something
    simple to test against. The diagnostics are meant to work on networks
    built with other libraries too.

    Args:
        beta: leak factor in [0, 1). Closer to 1 means a longer memory.
        threshold: potential at which the neuron fires.
    """

    def __init__(self, beta: float = 0.9, threshold: float = 1.0):
        super().__init__()
        if not 0.0 <= beta < 1.0:
            raise ValueError(f"beta must be in [0, 1), got {beta}")
        if threshold <= 0.0:
            raise ValueError(f"threshold must be positive, got {threshold}")
        self.beta = beta
        self.threshold = threshold
        self.v = None  # membrane potential, created on the first call

    def reset_state(self) -> None:
        """Forget the membrane potential. Call before each new sequence."""
        self.v = None

    def forward(self, current: torch.Tensor) -> torch.Tensor:
        if self.v is None or self.v.shape != current.shape:
            self.v = torch.zeros_like(current)
        v = self.beta * self.v + current
        spikes = (v >= self.threshold).to(current.dtype)
        self.v = v - self.threshold * spikes
        return spikes
