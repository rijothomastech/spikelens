import pytest
import torch

import spikelens as sl


def run(neuron, currents):
    """Feed a list of per-step currents, return stacked spikes."""
    neuron.reset_state()
    return torch.stack([neuron(c) for c in currents])


def test_first_spike_matches_hand_calculation():
    # beta=0.9, input 0.3 each step: V = 0.3, 0.57, 0.813, 1.0317 -> spike at step 3
    neuron = sl.LIF(beta=0.9, threshold=1.0)
    currents = [torch.tensor([0.3])] * 6
    spikes = run(neuron, currents).squeeze()
    assert spikes.tolist()[:4] == [0.0, 0.0, 0.0, 1.0]


def test_reset_by_subtraction_keeps_the_remainder():
    neuron = sl.LIF(beta=0.9, threshold=1.0)
    for _ in range(4):
        neuron(torch.tensor([0.3]))
    assert neuron.v.item() == pytest.approx(0.0317, abs=1e-4)


def test_no_input_never_spikes():
    neuron = sl.LIF()
    assert run(neuron, [torch.zeros(5)] * 20).sum() == 0


def test_strong_input_spikes_every_step():
    neuron = sl.LIF(beta=0.5, threshold=1.0)
    spikes = run(neuron, [torch.full((3,), 5.0)] * 5)
    assert spikes.sum() == 15


def test_leak_without_input_decays_potential():
    neuron = sl.LIF(beta=0.5, threshold=10.0)
    neuron(torch.tensor([1.0]))
    neuron(torch.zeros(1))
    assert neuron.v.item() == pytest.approx(0.5)


def test_reset_state_clears_memory():
    neuron = sl.LIF()
    neuron(torch.tensor([0.9]))
    neuron.reset_state()
    assert neuron.v is None


def test_works_on_batches_and_keeps_dtype():
    neuron = sl.LIF()
    out = neuron(torch.rand(8, 4))
    assert out.shape == (8, 4) and out.dtype == torch.float32


def test_invalid_arguments_raise():
    with pytest.raises(ValueError):
        sl.LIF(beta=1.0)
    with pytest.raises(ValueError):
        sl.LIF(threshold=0.0)
