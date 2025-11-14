import numpy as np

# ---------------- Activation Functions ----------------

class Activation:
    def linear(x): 
        return x

    def linear_derivative(x): 
        return np.ones_like(x)

    def relu(x): 
        return np.maximum(0, x)

    def relu_derivative(x): 
        return (x > 0).astype(float)

    def sigmoid(x): 
        return 1 / (1 + np.exp(-x))

    def sigmoid_derivative(x):
        s = Activation.sigmoid(x)
        return s * (1 - s)

# ---------------- Loss Functions ----------------

class MSELoss:
    def get_total_loss(self, outputs, expects):
        return np.mean((outputs - expects) ** 2)

    def get_output_gradients(self, outputs, expects):
        n = len(outputs)
        return (2 / n) * (outputs - expects)

class BCELoss:
    def get_total_loss(self, outputs, expects):
        eps = 1e-12
        outputs = np.clip(outputs, eps, 1 - eps)
        return -np.mean(expects * np.log(outputs) + (1 - expects) * np.log(1 - outputs))

    def get_output_gradients(self, outputs, expects):
        eps = 1e-12
        outputs = np.clip(outputs, eps, 1 - eps)
        return -(expects / outputs) + ((1 - expects) / (1 - outputs))

# ---------------- Network ----------------

class Network:
    def __init__(self, weights, biases, activations):
        self.weights = weights
        self.biases = biases
        self.activations = activations
        self.z_values = []
        self.a_values = []
        self.grad_w = [np.zeros_like(w) for w in weights]
        self.grad_b = [np.zeros_like(b) for b in biases]

    def forward(self, inputs):
        a = inputs
        self.a_values = [a]
        self.z_values = []

        for w, b, act_fn in zip(self.weights, self.biases, self.activations):
            z = np.dot(a, w) + b
            self.z_values.append(z)
            a = act_fn(z)
            self.a_values.append(a)

        return a

    def backward(self, output_gradients):
        delta = output_gradients

        for i in reversed(range(len(self.weights))):
            z = self.z_values[i]
            a_prev = self.a_values[i]
            act_deriv = self._activation_derivative(self.activations[i], z)

            delta = delta * act_deriv

            self.grad_w[i] = np.outer(a_prev, delta)
            self.grad_b[i] = delta.copy()
            if i > 0:  
                delta = np.dot(delta, self.weights[i].T)

    def zero_grad(self, lr):
        for i in range(len(self.weights)):
            self.weights[i] -= lr * self.grad_w[i]
            self.biases[i] -= lr * self.grad_b[i]

    def _activation_derivative(self, act_fn, z):
        if act_fn == Activation.linear:
            return Activation.linear_derivative(z)
        elif act_fn == Activation.relu:
            return Activation.relu_derivative(z)
        elif act_fn == Activation.sigmoid:
            return Activation.sigmoid_derivative(z)

# ---------------------- Model 1 ----------------------

def model1():
    print("------ Model 1 ------")
    print("------ Task 1 ------")

    np.set_printoptions(precision=8, suppress=True)

    weights = [
        np.array([[0.5, 0.6], [0.2, -0.6]]),  
        np.array([[0.8], [-0.5]]),            
        np.array([[0.6, -0.3]])               
    ]

    biases = [
        np.array([0.3, 0.25]),
        np.array([0.6]),
        np.array([0.4, 0.75])
    ]

    activations = [Activation.relu, Activation.linear, Activation.linear]
    nn = Network(weights, biases, activations)

    expects = np.array([0.8, 1.0])
    loss_fn = MSELoss()
    lr = 0.01
    x = np.array([1.5, 0.5])

    for epoch in range(1000):
        outputs = nn.forward(x)
        loss = loss_fn.get_total_loss(outputs, expects)
        grads = loss_fn.get_output_gradients(outputs, expects)
        nn.backward(grads)
        nn.zero_grad(lr)

    for i, (w, b) in enumerate(zip(nn.weights, nn.biases)):
        print(f"Layer {i}")
        print(w)
        print(b)

    print("------ Task 2 ------")
    print("Total Loss", loss)

# ---------------------- Model 2 ----------------------

def model2():
    print("------ Model 2 ------")
    print("------ Task 1 ------")

    np.set_printoptions(precision=8, suppress=True)

    weights = [
        np.array([[0.5, 0.6], [0.2, -0.6]]),  
        np.array([[0.8], [0.4]])              
    ]

    biases = [
        np.array([0.3, 0.25]),
        np.array([-0.5])
    ]

    activations = [Activation.relu, Activation.sigmoid]
    nn = Network(weights, biases, activations)

    expects = np.array([1.0])
    loss_fn = BCELoss()
    lr = 0.1
    x = np.array([0.75, 1.25])

    for epoch in range(1000):
        outputs = nn.forward(x)
        loss = loss_fn.get_total_loss(outputs, expects)
        grads = loss_fn.get_output_gradients(outputs, expects)
        nn.backward(grads)
        nn.zero_grad(lr)

    for i, (w, b) in enumerate(zip(nn.weights, nn.biases)):
        print(f"Layer {i}")
        print(w)
        print(b)

    print("------ Task 2 ------")
    print("Total Loss", loss)

# ---------------------- Run ----------------------

if __name__ == "__main__":
    model1()
    model2()
