from value import Value
from draw_dot import draw_dot

def main():
    a = Value(2.0, label="a")
    b = Value(-3.0, label="b")
    e = Value(10.0, label="e")
    # Forward
    c = a * b
    c.label = 'c'
    d = c + e
    d.label = 'd'
    out = d.tanh()
    out.label = 'out'
    

    # Backward
    out.backward()

    # draw graph nodes
    draw_dot(out)


if __name__ == "__main__":
    main()