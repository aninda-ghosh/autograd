# autograd/nn.py
# --------------
# Neural Network abstraction layers built on top of the scalar `Value` autograd engine.
# Implements PyTorch-style API components: Module, Neuron, Layer, and MLP.

import random
from .engine import Value

class Module:
    """
    Base class for all neural network modules (Neuron, Layer, MLP).
    Provides utility methods shared across all layers.
    """
    def zero_grad(self):
        """
        Resets all parameter gradients to 0.0 before performing a new backpropagation pass.
        """
        for p in self.parameters():
            p.grad = 0.0

    def parameters(self):
        """
        Returns a list of all learnable Value parameters (weights and biases) in this module.
        Overridden by child classes.
        """
        return []

class Neuron(Module):
    """
    Single artificial neuron containing weights w and bias b.
    Computes activation output: act = tanh(sum(w_i * x_i) + b)
    """
    def __init__(self, nin, nonlin=True, label=''):
        self.label = label
        prefix = f"{label}_" if label else ""
        # Initialize `nin` weights randomly between -1.0 and 1.0 with unique labels
        self.w = [Value(random.uniform(-1, 1), label=f'{prefix}w{i}') for i in range(nin)]
        
        # Bias parameter initialized to 0.0 with unique label
        self.b = Value(0.0, label=f'{prefix}b')
        
        # Boolean flag indicating whether to apply non-linear activation (tanh)
        self.nonlin = nonlin

    def __call__(self, x):
        # Calculate dot product: sum(w_i * x_i for all i) + bias b
        # `sum(generator, start)` adds all products together starting from self.b
        act = sum((wi*xi for wi, xi in zip(self.w, x)), self.b)
        
        # Pass through tanh non-linearity if enabled, else return raw linear activation
        return act.tanh() if self.nonlin else act

    def parameters(self):
        # Return list of all weight parameters plus bias
        return self.w + [self.b]

    def __repr__(self):
        return f"{'Tanh' if self.nonlin else 'Linear'}Neuron({len(self.w)})"

class Layer(Module):
    """
    Layer consisting of `nout` neurons running in parallel on inputs of size `nin`.
    """
    def __init__(self, nin, nout, label='', **kwargs):
        self.label = label
        prefix = f"{label}_" if label else ""
        # Construct `nout` individual Neuron instances with unique labels (e.g. n0, n1)
        self.neurons = [Neuron(nin, label=f'{prefix}n{i}', **kwargs) for i in range(nout)]

    def __call__(self, x):
        # If input x is a single Value scalar from a previous 1-neuron layer, wrap it in a list
        if isinstance(x, Value):
            x = [x]
        # Evaluate every neuron in the layer with input vector `x`
        outs = [n(x) for n in self.neurons]
        
        # If single neuron in layer, unpack and return single Value scalar instead of list
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        # Flatten all parameter lists from every neuron into a single list
        return [p for n in self.neurons for p in n.parameters()]

    def __repr__(self):
        return f"Layer of [{', '.join(str(n) for n in self.neurons)}]"

class MLP(Module):
    """
    Multi-Layer Perceptron (deep feedforward neural network).
    """
    def __init__(self, nin, nouts):
        # Combine input dimensions with output dimensions list [nin, nout1, nout2, ...]
        sz = [nin] + nouts
        
        # Instantiate sequence of Layer objects connecting adjacent dimensions sz[i] -> sz[i+1]
        # Disable non-linearity on final output layer for regression tasks
        self.layers = [Layer(sz[i], sz[i+1], label=f'L{i}', nonlin=(i!=len(nouts)-1)) for i in range(len(nouts))]

    def __call__(self, x):
        # Forward pass: pass x through each layer sequentially
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        # Collect parameters across all sequential layers
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self):
        return f"MLP of [{', '.join(str(layer) for layer in self.layers)}]"
