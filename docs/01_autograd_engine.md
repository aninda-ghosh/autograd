# 01. Autograd Engine & Automatic Differentiation

The **Autograd Engine** (`autograd/engine.py`) is the core computational module of this repository. It provides a scalar-level data structure, `Value`, that tracks scalar values, builds dynamic **Directed Acyclic Graphs (DAGs)** of arithmetic operations, and performs **Reverse-Mode Automatic Differentiation** (backpropagation).

---

## 📐 Mathematical Foundation

Automatic differentiation calculates exact derivatives of functions specified by computer programs.

### 1. The Chain Rule of Calculus

For a composite function $L(f(x))$, the derivative of $L$ with respect to $x$ is given by multiplying local derivatives:

$$\frac{\partial L}{\partial x} = \frac{\partial L}{\partial f} \cdot \frac{\partial f}{\partial x}$$

When a node $x$ contributes to multiple downstream nodes $y$ and $z$ ($L = g(y, z)$), gradients accumulate additively:

$$\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} \frac{\partial y}{\partial x} + \frac{\partial L}{\partial z} \frac{\partial z}{\partial x}$$

This additive accumulation is why `self.grad += ...` is used instead of direct assignment `self.grad = ...`.

---

## 🛠️ The `Value` Class Structure

Each `Value` instance represents a scalar quantity in the computational graph:

```python
class Value:
    def __init__(self, data, _children=(), _op='', label=''):
        self.data = float(data)  # Numerical scalar value
        self.grad = 0.0          # Accumulated gradient (dL/dValue)
        self._backward = lambda: None  # Local backpropagation closure
        self._prev = set(_children)   # Parent nodes in expression graph
        self._op = _op           # Operator label ('+', '*', 'tanh', etc.)
        self.label = label       # Human-readable variable name
```

---

## 🔄 Primitive Operations & Local Closures

Every forward operation (`+`, `*`, `tanh`, `**`, etc.) creates a new `Value` node, stores references to input operands, and defines a `_backward()` closure that implements the local chain rule derivative.

### Addition ($out = a + b$)

- **Forward**: $out = a + b$
- **Local Derivatives**: $\frac{\partial out}{\partial a} = 1.0$, $\frac{\partial out}{\partial b} = 1.0$
- **Implementation**:
  ```python
  def __add__(self, other):
      other = other if isinstance(other, Value) else Value(other)
      out = Value(self.data + other.data, (self, other), '+')
      def _backward():
          self.grad += 1.0 * out.grad
          other.grad += 1.0 * out.grad
      out._backward = _backward
      return out
  ```

### Multiplication ($out = a \cdot b$)

- **Forward**: $out = a \cdot b$
- **Local Derivatives**: $\frac{\partial out}{\partial a} = b$, $\frac{\partial out}{\partial b} = a$
- **Implementation**:
  ```python
  def __mul__(self, other):
      other = other if isinstance(other, Value) else Value(other)
      out = Value(self.data * other.data, (self, other), '*')
      def _backward():
          self.grad += other.data * out.grad
          other.grad += self.data * out.grad
      out._backward = _backward
      return out
  ```

### Hyperbolic Tangent ($out = \tanh(x)$)

- **Forward**: $out = \tanh(x)$
- **Local Derivative**: $\frac{d(\tanh(x))}{dx} = 1 - \tanh^2(x)$
- **Implementation**:
  ```python
  def tanh(self):
      x = self.data
      t = math.tanh(x)
      out = Value(t, (self,), 'tanh')
      def _backward():
          self.grad += (1.0 - t**2) * out.grad
      out._backward = _backward
      return out
  ```

---

## 🌲 Topological Sort & Global Backpropagation

To execute backpropagation in the correct order, parent nodes must be evaluated before their inputs (reverse topological ordering of the DAG).

### Topological Order Algorithm

1. Perform Depth-First Search (DFS) starting from the loss node.
2. Append each node to a list only after visiting all of its children (`_prev`).
3. Reverse the resulting list to obtain top-down execution order.

```python
def backward(self):
    topo = []
    visited = set()
    def build_topo(v):
        if v not in visited:
            visited.add(v)
            for child in v._prev:
                build_topo(child)
            topo.append(v)
    build_topo(self)

    # Seed root node gradient dL/dL = 1.0
    self.grad = 1.0
    
    # Backpropagate in reverse topological order
    for node in reversed(topo):
        node._backward()
```

---

## ⚡ Summary of Operations

| Operation | Forward Pass | Local Backward Rule |
|---|---|---|
| `a + b` | $a + b$ | `a.grad += 1.0 * out.grad`; `b.grad += 1.0 * out.grad` |
| `a * b` | $a \cdot b$ | `a.grad += b.data * out.grad`; `b.grad += a.data * out.grad` |
| `a ** k` | $a^k$ | `a.grad += (k * a.data**(k-1)) * out.grad` |
| `a.tanh()` | $\tanh(a)$ | `a.grad += (1 - out.data**2) * out.grad` |
| `a.exp()` | $e^a$ | `a.grad += out.data * out.grad` |
| `-a` | $-a$ | `a.grad += -1.0 * out.grad` |
