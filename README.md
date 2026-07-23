# 🧠 Deep Learning & Autograd From Scratch

A clean, educational Python implementation of a scalar-level **Automatic Differentiation (Autograd) Engine** and **Neural Network Components** (`Neuron`, `Layer`, `MLP`) built from fundamental mathematical principles.

---

## 📂 Project Structure

```text
autograd/
├── autograd/                   # Core Autograd & NN Package
│   ├── engine.py               # Scalar Value class & DAG backpropagation
│   ├── nn.py                   # Neural Network modules (Module, Neuron, Layer, MLP)
│   └── visualize.py            # Graphviz rendering utilities (trace, draw_dot)
├── docs/                       # Technical Guides & Theoretical Documentation
│   ├── 01_autograd_engine.md   # Autograd theory, chain rule, & topological sort
│   ├── 02_neural_network_modules.md # Modular NN design, activations, & weight init
│   ├── 03_training_and_optimization.md # Loss functions, SGD, & numerical stability
│   └── 04_graph_visualization.md # Computational graph tracing & rendering
├── autograd_playground.ipynb   # Interactive Autograd & Computational Graph tutorial
├── digit_recognizer.ipynb      # 8x8 Handwritten Digit classifier notebook
├── xor-learner.ipynb           # XOR logic gate classifier notebook
├── CHANGELOG.md                # Project version history
└── README.md                   # Project Overview & Guide
```

---

## 🐍 Core Programs & Package Modules

- **[engine.py](autograd/engine.py)** (`Value` class): Scalar autograd engine implementing dynamic DAG construction and reverse-mode automatic differentiation.
- **[nn.py](autograd/nn.py)** (`Module`, `Neuron`, `Layer`, `MLP`): Modular neural network building blocks with activation functions and Xavier weight initialization.
- **[visualize.py](autograd/visualize.py)** (`draw_dot`, `trace`): Graphviz computational graph tracing and rendering utilities.

---

## 📓 Interactive Notebooks

- **[autograd_playground.ipynb](autograd_playground.ipynb)** — Hands-on tutorial on scalar autograd, manual vs automatic differentiation, and computational graph visualization.
- **[xor-learner.ipynb](xor-learner.ipynb)** — Training an MLP to solve the non-linearly separable XOR classification problem.
- **[digit_recognizer.ipynb](digit_recognizer.ipynb)** — Training an MLP on 8x8 pixel handwritten digit images (`sklearn.datasets.load_digits`).

---

## 📚 Technical Documentation

- **[01. Autograd Engine & Backpropagation](docs/01_autograd_engine.md)** — Mathematical foundation of autograd, chain rule, local derivatives, and topological sorting.
- **[02. Neural Network Modules](docs/02_neural_network_modules.md)** — Architectural design of `Neuron`, `Layer`, `MLP`, activation functions, and weight initialization.
- **[03. Training & Optimization](docs/03_training_and_optimization.md)** — Loss functions, SGD optimization, loss normalization, and gradient clipping.
- **[04. Computational Graph Visualization](docs/04_graph_visualization.md)** — Graph tracing algorithm and Graphviz SVG rendering.
- **[CHANGELOG.md](CHANGELOG.md)** — Project version history and change log.
