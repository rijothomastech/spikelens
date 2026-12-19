"""Day 1: watch one LIF neuron integrate, leak and fire."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import spikelens as sl

steps = 40
neuron = sl.LIF(beta=0.9, threshold=1.0)
neuron.reset_state()

potentials, spike_times = [], []
for t in range(steps):
    before = neuron.v.clone() if neuron.v is not None else torch.zeros(1)
    spike = neuron(torch.tensor([0.3]))
    # Potential just before the reset, so you can see it cross the threshold.
    potentials.append((neuron.beta * before + 0.3).item())
    if spike.item() == 1.0:
        spike_times.append(t)

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(potentials, label="membrane potential")
ax.axhline(1.0, color="red", linestyle="--", label="threshold")
ax.vlines(spike_times, 1.0, 1.25, color="black", label="spike")
ax.set_xlabel("timestep")
ax.set_ylabel("V")
ax.set_ylim(0.2, 1.55)
ax.legend(loc="upper left", ncol=3, fontsize=8)
fig.tight_layout()
fig.savefig("day1_lif.png", dpi=150)
print("spikes at steps:", spike_times)
