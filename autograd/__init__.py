# autograd/__init__.py
# ---------------------
# Package initialization file.
# Exposes key classes and functions directly at the root package level so users can write:
#   from autograd import Value, draw_dot, trace
# instead of navigating submodules.

from .engine import Value
from .nn import Module, Neuron, Layer, MLP
from .visualize import trace, draw_dot

__all__ = ["Value", "Module", "Neuron", "Layer", "MLP", "trace", "draw_dot"]

