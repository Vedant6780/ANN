import numpy as np


class Perceptron:
    def __init__(self, input_size):
        self.weights = np.zeros(input_size)
        self.bias = 0

    def predict(self, x):
        return 1 if np.dot(x, self.weights) + self.bias >= 0 else 0

    def train(self, X, y, epochs=10, lr=0.1):
        for _ in range(epochs):
            for xi, target in zip(X, y):
                prediction = self.predict(xi)
                error = target - prediction

                self.weights += lr * error * xi
                self.bias += lr * error


X = np.array([[ord(str(i)) % 2] for i in range(10)])

y = np.array([0 if i % 2 == 0 else 1 for i in range(10)])

p = Perceptron(1)

p.train(X, y)

for i in range(10):
    result = p.predict([ord(str(i)) % 2])
    print(f"{i}: {'Even' if result == 0 else 'Odd'}")
