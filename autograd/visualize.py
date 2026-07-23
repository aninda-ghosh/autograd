# autograd/visualize.py
# --------------------
# Graphviz visualization utilities for plotting computation graphs.

from graphviz import Digraph

def trace(root):
    """
    Recursively builds a set of all nodes and directed edges in the computational graph leading to root.
    """
    nodes, edges = set(), set()
    
    # Recursive helper function performing depth-first search graph traversal
    def build(v):
        if v not in nodes:
            nodes.add(v)
            # Traverse through direct parent dependency nodes recorded in v._prev
            for child in v._prev:
                edges.add((child, v))
                build(child)
                
    build(root)
    return nodes, edges

def draw_dot(root):
    """
    Returns a Graphviz Digraph rendering visual representation of the autograd computation graph.
    """
    # Create Digraph specifying SVG format and left-to-right graph orientation
    dot = Digraph(format='svg', graph_attr={'rankdir': 'LR'})
    
    nodes, edges = trace(root)
    for n in nodes:
        uid = str(id(n)) # Unique string identifier based on object memory address
        
        # For any Value node in graph, create a rectangular record node showing (label | data | grad)
        dot.node(name=uid, label="{ %s | data %.4f | grad %.4f }" % (n.label, n.data, n.grad), shape='record')
        
        if n._op:
            # If value was created by a math operation (+, *, tanh), draw an operation circle node
            dot.node(name=uid + n._op, label=n._op)
            
            # Connect operation circle node to output node
            dot.edge(uid + n._op, uid)

    for n1, n2 in edges:
        # Draw directed edge from input node n1 to operation circle of node n2
        dot.edge(str(id(n1)), str(id(n2)) + n2._op)

    return dot
