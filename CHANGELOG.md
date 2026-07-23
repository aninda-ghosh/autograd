# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [v0.1.0] - 2026-07-23

### Added
- **Scalar Autograd Engine (`autograd.engine.Value`)**:
  - Dynamic Directed Acyclic Graph (DAG) construction for scalar math operations (`+`, `-`, `*`, `/`, `**`, `tanh`, `exp`).
  - Reverse-Mode Automatic Differentiation using topological sorting and additive gradient accumulation (`self.grad += ...`).
- **Neural Network Modules (`autograd.nn`)**:
  - Base `Module` class with gradient zeroing (`zero_grad()`) and parameter management.
  - `Neuron` implementation featuring Xavier/Glorot uniform weight initialization ($W \sim U[-1/\sqrt{n_{in}}, 1/\sqrt{n_{in}}]$).
  - `Layer` and `MLP` abstractions for constructing multi-layer feedforward networks.
- **Graph Visualization (`autograd.visualize`)**:
  - `trace()` algorithm for DAG traversal.
  - `draw_dot()` for rendering interactive Graphviz node-edge diagrams showing scalar data values and backward gradients.
- **Interactive Notebooks**:
  - `autograd_playground.ipynb`: Hands-on introduction to autograd and computational graphs.
  - `xor-learner.ipynb`: MLP classifier for the non-linearly separable XOR logic gate problem.
  - `digit_recognizer.ipynb`: MLP classifier for 8x8 pixel handwritten digit images (`sklearn.datasets.load_digits`).
- **Technical Documentation (`docs/`)**:
  - `01_autograd_engine.md`: Mathematical theory of autograd, chain rule, and topological sort.
  - `02_neural_network_modules.md`: Architecture of neurons, layers, MLPs, and weight initialization.
  - `03_training_and_optimization.md`: SGD training loop, loss normalization, and gradient clipping.
  - `04_graph_visualization.md`: Computational graph tracing and Graphviz rendering.
- **Unit Tests (`tests/test_engine.py`)**:
  - Pytest test suite for validating scalar operations, forward evaluations, and backpropagation gradients.
