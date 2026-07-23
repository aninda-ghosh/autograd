# 03. Training & Optimization Guide

This guide explains the step-by-step training loop, loss formulation, gradient descent updates, and numerical stability techniques used when training neural networks with `autograd`.

---

## 🔁 The Optimization Loop

Training a neural network consists of four sequential steps executed inside an epoch loop:

```python
for epoch in range(epochs):
    # 1. Forward Pass: Compute predictions and Loss
    ypred = [model(x) for x in X_train]
    loss = sum((yout - ygt)**2 for ygt, yout in zip(y_train, ypred)) * (1.0 / len(X_train))
    
    # 2. Zero Gradients: Clear old accumulated gradients
    model.zero_grad()
    
    # 3. Backward Pass: Backpropagate loss to compute dLoss/dp
    loss.backward()
    
    # 4. SGD Parameter Update: Adjust weights and biases
    for p in model.parameters():
        p.data -= learning_rate * p.grad
```

---

## 📉 Loss Functions

### Mean Squared Error (MSE)
For regression or binary classification targets $y_i \in \{0.0, 1.0\}$:

$$\text{MSE Loss} = \frac{1}{N} \sum_{i=1}^N (\hat{y}_i - y_i)^2$$

In Python:
```python
loss = sum((yout - ygt)**2 for ygt, yout in zip(y_train, ypred)) * (1.0 / N)
```

---

## ⚙️ Stochastic Gradient Descent (SGD)

Parameter values are updated in the direction opposite to the gradient to minimize loss:

$$\theta_{t+1} = \theta_t - \eta \cdot \nabla_\theta \mathcal{L}$$

where $\eta$ is the learning rate (`learning_rate`).

---

## 🛡️ Numerical Stability & Engineering Best Practices

When training high-dimensional models (e.g. 64-input digit images), uncalibrated gradients can explode. The following techniques ensure stable convergence:

### 1. Loss Normalization ($\frac{1}{N}$)
Unnormalized sum-of-squares loss scales linearly with dataset length $N$. Multiplying loss by $\frac{1}{N}$ ensures gradient magnitudes remain independent of batch size.

### 2. Gradient Clipping
Gradient values are clipped to a bounded range $[-C, C]$ to prevent single large steps from destabilizing learned parameters:

```python
for p in model.parameters():
    grad_clipped = max(-1.0, min(1.0, p.grad))  # Clip to [-1.0, 1.0]
    p.data -= learning_rate * grad_clipped
```

### 3. Built-in C `math.tanh`
Instead of raw mathematical exponentiation $\frac{e^{2x} - 1}{e^{2x} + 1}$ (which overflows `float` at $x > 350$), Python's standard `math.tanh(x)` function handles extreme inputs safely without `OverflowError`.
