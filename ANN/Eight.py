import numpy as np


# Sigmoid activation function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# Derivative of sigmoid
def sigmoid_derivative(x):
    return x * (1 - x)


# Input data (XOR problem)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])

# Expected output
y = np.array([[0], [1], [1], [0]])


# Initialize weights
input_hidden = np.random.rand(2, 2)
hidden_output = np.random.rand(2, 1)

# Biases
bias_hidden = np.random.rand(1, 2)
bias_output = np.random.rand(1, 1)

# Learning rate
lr = 0.1


# Training
for _ in range(10000):

    # Forward propagation
    hidden_layer = sigmoid(np.dot(X, input_hidden) + bias_hidden)

    output_layer = sigmoid(np.dot(hidden_layer, hidden_output) + bias_output)

    # Error
    error = y - output_layer

    # Backpropagation
    d_output = error * sigmoid_derivative(output_layer)

    hidden_error = d_output.dot(hidden_output.T)

    d_hidden = hidden_error * sigmoid_derivative(hidden_layer)

    # Update weights and biases
    hidden_output += hidden_layer.T.dot(d_output) * lr

    input_hidden += X.T.dot(d_hidden) * lr

    bias_output += np.sum(d_output, axis=0, keepdims=True) * lr

    bias_hidden += np.sum(d_hidden, axis=0, keepdims=True) * lr


# Testing
print("Output after training:\n")

print(output_layer)
