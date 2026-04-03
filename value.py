from draw_dot import draw_dot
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
            self.grad += out.grad
            other.grad += out.grad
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
            self.grad += other.grad * out.grad
            other.grad += self.grad * out.grad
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
        t = (math.exp(2**x) -1) / math.exp(2**x) +1
        out = Value(t, _op='tanh', _children=(self, ))

        def _backward():
            self.grad += (1 - t**2) * out.grad
        out._backward = _backward()

        return out
    


if __name__ == "__main__":
    a = Value(5.0, label="a")
    b = Value(2.0, label="b")
    e = Value(-3.0, label="e")
    c = a * b
    c.label = 'c'
    d = c + e
    d.label = 'd'
    out = d.tanh()
    out.grad = 1.0
    out._backward()


    draw_dot(out)