"""SpikeLens: see why your spiking neural network is not training."""

from . import neurons
from .neurons import LIF

__version__ = "0.0.1"
__all__ = ["LIF", "__version__", "neurons"]
