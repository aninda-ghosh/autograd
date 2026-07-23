# 02. Neural Network Modules & Architecture

The **Neural Network Package** (`autograd/nn.py`) builds higher-level deep learning abstractions (`Module`, `Neuron`, `Layer`, `MLP`) on top of the scalar `Value` autograd engine.

---

## 🏛️ Component Hierarchy

```text
Module (Base Class)
  └── Layer
        └── Neuron
              └── Value (Weights & Biases)

MLP (Sequential Container of Layers)
```

---

## 1. Base Class: `Module`

Every neural network component inherits from `Module`. It provides standard utilities for gradient management and parameter retrieval:

```python
class Module:
    def zero_grad(self):
        """Clears accumulated gradients across all parameters."""
        for p in self.parameters():
            p.grad = 0.0

    def parameters(self):
        """Returns flat list of trainable Value parameters."""
        return []
```

---

## 2. Artificial Neuron (`Neuron`)

A `Neuron` computes a weighted sum of input scalar values $x = [x_0, x_1, \dots, x_{n-1}]$, adds a bias $b$, and optionally applies an activation function $g(\cdot)$:

$$y = g\left( \sum_{i=0}^{n-1} w_i x_i + b \right)$$

### Implementation Details:

```python
class Neuron(Module):
    def __init__(self, nin, nonlin=True, label=''):
        self.label = label
        prefix = f"{label}_" if label else ""
        
        # Xavier/Glorot Initialization: scale weights by 1 / sqrt(nin)
        bound = 1.0 / (nin ** 0.5) if nin > 0 else 1.0
        self.w = [Value(random.uniform(-bound, bound), label=f'{prefix}w{i}') for i in range(nin)]
        self.b = Value(0.0, label=f'{prefix}b')
        self.nonlin = nonlin

    def __call__(self, x):
        # Weighted sum: sum(w_i * x_i) + b
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh() if self.nonlin else act
```

### Weight Initialization (Xavier / Glorot Uniform)
To prevent exploding or vanishing activations when $n_{in}$ is large (e.g. 64 input features in image data), initial weights are sampled uniformly from:

$$W_{ij} \sim U\left( -\frac{1}{\sqrt{n_{in}}}, \frac{1}{\sqrt{n_{in}}} \right)$$

---

## 3. Parallel Neuron Layer (`Layer`)

A `Layer` evaluates $n_{out}$ neurons in parallel on an input vector of dimension $n_{in}$:

```python
class Layer(Module):
    def __init__(self, nin, nout, label='', **kwargs):
        self.label = label
        prefix = f"{label}_" if label else ""
        self.neurons = [Neuron(nin, label=f'{prefix}n{i}', **kwargs) for i in range(nout)]

    def __call__(self, x):
        # Handle scalar Value input from preceding single-neuron layer
        if isinstance(x, Value):
            x = [x]
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs
```

---

## 4. Multi-Layer Perceptron (`MLP`)

An `MLP` connects a sequence of layers where input dimension $nin$ passes through hidden dimensions $nouts = [h_1, h_2, \dots, h_k]$:

```python
class MLP(Module):
    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        # Disable non-linearity (tanh) on final output layer for regression/linear logits
        self.layers = [
            Layer(sz[i], sz[i+1], label=f'L{i}', nonlin=(i != len(nouts)-1))
            for i in range(len(nouts))
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
```

---

## 🏷️ Unique Parameter Labeling

Each weight and bias parameter is assigned a unique label during construction (e.g. `L0_n0_w0`, `L0_n0_b`). This makes parameter inspection and computational graph visualization clear and easy to debug.
