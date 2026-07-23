# autograd/engine.py
# --------------------
# Core scalar Autograd Engine implementation.
# Wraps Python numbers in a `Value` object that keeps track of the computation
# graph and automatically computes derivatives using the Chain Rule.

import math

class Value:
    """
    Stores a single scalar float data point and its gradient (derivative) in a computational graph.
    """
    def __init__(self, data, _children=(), _op='', label=''):
        # The numerical scalar stored inside this node (e.g. 3.0 or -2.5)
        self.data = data
        
        # Derivative of final Loss w.r.t. this node (dLoss / dNode). Initialized to 0.0
        self.grad = 0.0
        
        # Internal function closure to propagate gradients backward to self._prev children.
        # Defaults to a dummy function that does nothing.
        self._backward = lambda: None
        
        # Set of parent child nodes that produced this Value node (dependencies)
        self._prev = set(_children)
        
        # String representing the math operation that produced this node ('+', '*', '**', 'tanh', etc.)
        self._op = _op
        
        # Optional string label for visual debugging in Graphviz diagrams
        self.label = label

    def __repr__(self):
        # Printable string representation for print() and debugging
        return f"Value(data={self.data}, grad={self.grad})"

    def __add__(self, other):
        # Overloads addition: `a + b`
        # Convert raw Python int/float into a Value instance if needed
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')

        # Chain rule step for addition: d(x + y)/dx = 1, d(x + y)/dy = 1
        # Accumulate (+-) gradient into children: self.grad += 1.0 * out.grad
        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward

        return out

    def __mul__(self, other):
        # Overloads multiplication: `a * b`
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')

        # Chain rule step for multiplication: d(x * y)/dx = y, d(x * y)/dy = x
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward

        return out

    def __pow__(self, other):
        # Overloads exponentiation: `a ** n` where n is a raw int or float scalar
        assert isinstance(other, (int, float)), "Power exponent must be an int or float"
        out = Value(self.data ** other, (self,), f'**{other}')

        # Chain rule step for power: d(x^n)/dx = n * x^(n-1)
        def _backward():
            self.grad += (other * (self.data ** (other - 1))) * out.grad
        out._backward = _backward

        return out

    def relu(self):
        # Applies Rectified Linear Unit activation: max(0, x)
        out = Value(self.data if self.data > 0 else 0, (self,), 'ReLU')

        # Derivative of ReLU: 1.0 if input > 0 else 0.0
        def _backward():
            self.grad += (1.0 if self.data > 0 else 0.0) * out.grad
        out._backward = _backward

        return out

    def tanh(self):
        # Hyperbolic tangent activation: tanh(x) = (e^2x - 1)/(e^2x + 1)
        x = self.data
        t = (math.exp(2*x) - 1)/(math.exp(2*x) + 1)
        out = Value(t, (self,), 'tanh')

        # Derivative of tanh(x) w.r.t x is: 1 - tanh(x)^2
        def _backward():
            self.grad += (1.0 - t**2) * out.grad
        out._backward = _backward

        return out

    def exp(self):
        # Exponential function e^x
        x = self.data
        out = Value(math.exp(x), (self,), 'exp')

        # Derivative of e^x w.r.t x is e^x (which equals out.data)
        def _backward():
            self.grad += out.data * out.grad
        out._backward = _backward

        return out

    def backward(self):
        """
        Triggers backpropagation starting from this root node (typically Loss).
        Uses Topological Sort via Depth-First Search (DFS) to process nodes in correct order.
        """
        topo = []
        visited = set()
        
        # Depth-first search traversal to order computational nodes
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
                
        build_topo(self)

        # Base case: The derivative of the output w.r.t itself is d(root)/d(root) = 1.0
        self.grad = 1.0
        
        # Process every node in reverse topological order calling their _backward() logic
        for node in reversed(topo):
            node._backward()

    # --- Operator Helper Extensions ---
    
    # Overloads unary negation `-a` as `a * -1`
    def __neg__(self): 
        return self * -1

    # Overloads subtraction `a - b` as `a + (-b)`
    def __sub__(self, other): 
        return self + (-other)

    # Handles reverse subtraction `2.0 - a` as `2.0 + (-a)`
    def __rsub__(self, other): 
        return other + (-self)

    # Handles reverse addition `2.0 + a` as `a + 2.0`
    def __radd__(self, other): 
        return self + other

    # Handles reverse multiplication `2.0 * a` as `a * 2.0`
    def __rmul__(self, other): 
        return self * other

    # Overloads division `a / b` as `a * (b ** -1)`
    def __truediv__(self, other): 
        return self * (other**-1)

    # Handles reverse division `2.0 / a` as `2.0 * (a ** -1)`
    def __rtruediv__(self, other): 
        return other * (self**-1)
