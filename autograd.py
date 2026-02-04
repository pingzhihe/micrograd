import random
from value import Value

class Neuron:
    def __init__(self, nin):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))
    
    ## __call__: python 的魔法方法， 可以让一个对象像函数一样被调用 同时进行前向传播 
    def __call__(self, x):
        act = sum((wi*xi for wi, xi in zip(self.w,x)), self.b)
        out = act.tanh()
        return out

    def parameters(self):
        return self.w + [self.b]

class Layer:
    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]

    ## 前向传播一层
    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]

class MLP:
    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i+1]) for i in range(len(nouts))]
    

    ## 前向传播 整个 nn
    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]



## Define the neuron network

x = [2.0, 3.0, -1.0]
n = MLP(3, [4,4,1])
n(x)


xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
]
ys = [1.0, -1.0, -1.0, 1.0] # targets


for k in range(50):
    ypred = [n(x) for x in xs] ## Forward
    loss = sum((yout - ygt) **2 for ygt, yout in zip(ys, ypred))


    ## 相当于 pytorch的  .zero_grad()
    for p in n.parameters():
        p.grad = 0.0    # Never forget to zero the gradients before backward!!!

    ## 自动求导
    
    loss.backward()

    ## 梯度下降
    for p in n.parameters():
        p.data += - 0.01 * p.grad
    
    print(f"{k:2d} steps| {loss.data} loss")



print(f"\nThe network has totally {len(n.parameters())} parameters")