import math

class Value:

    def __init__(self, data=0.0, _children=(), _op='', label=''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __call__(self, x):
        return Value(data=x)

    def __repr__(self):
        return f"Value(data={self.data})"
    
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(data=other)

        out =  Value(
            data = self.data + other.data,
            _children=(self, other),
            _op='+'
        )

        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward

        return out
    
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(data=other)
        out = Value(
            data = self.data * other.data,
            _children = (self, other),
            _op = '*'
            )
        
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        
        return out
    
    def __pow__(self, other):
        out = Value(
            data = self.data ** other.data,
            _children = (self, other),
            _op = '**'
        )

        return out
    
    def tanh(self):
        x = self.data
        t = (math.exp(2*x) -1) / (math.exp(2*x) +1)
        out = Value(t, _op='tanh', _children=(self, ))

        def _backward():
            self.grad = (1 - t**2) * out.grad
        out._backward = _backward

        return out
    
    def backward(self):
        nodes = set()

        def _build_graph(root):
            if root.label not in nodes:
                nodes.add(root)

                for node in root._prev:
                    _build_graph(node)

        _build_graph(self)
        
        self.grad = 1.0
        for node in reversed(list(nodes)):
            print(node.label)
            node._backward()