# SpikeLens

Find out why your spiking neural network is not training.

Spiking neural networks fail quietly. Neurons go dead, layers saturate, spikes
vanish with depth, and the loss just stays flat. SpikeLens is an open-source
Python tool that will attach to a PyTorch spiking network, whatever library
built it, and report layer by layer what is going wrong and what to try.

**Status: day 1 of a public build. Nothing here is ready to use yet.** Only a
small reference neuron exists so far. It is there so the diagnostics have
something simple to be tested against.

```python
import torch
import spikelens as sl

neuron = sl.LIF(beta=0.9, threshold=1.0)
neuron.reset_state()
for t in range(6):
    print(t, neuron(torch.tensor([0.3])).item())
```

## Planned

- Detect spiking layers in a model and record firing rates per layer.
- Flag dead, saturated and silent layers, and activity that collapses with depth.
- Check per-layer gradient health during training.
- Suggest fixes, with references to the papers behind each check.
- Work with snnTorch, SpikingJelly and Norse models.

## Related work

SpikingJelly, Norse, snnTorch, Sinabs and Lava are mature libraries for building
SNNs. sc-neurocore includes a training profiler inside its own framework.
SpikeLens aims to be a separate, framework-agnostic tool that is tied to the
published theory on activity propagation and initialisation. I have not
verified that no other such tool exists.

## Install for development

```bash
pip install -e ".[dev]"
pytest
```

## Licence

MIT.
