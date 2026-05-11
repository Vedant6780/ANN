import numpy as np


# -----------------------------
# Sigmoid activation function
# -----------------------------
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def sigmoid_derivative(x):
    return x * (1 - x)


# -----------------------------
# XOR Input and Output
# -----------------------------
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])

# Target output
y = np.array([[0], [1], [1], [0]])

# -----------------------------
# Initialize weights and biases
# -----------------------------
np.random.seed(1)

# 2 input neurons → 2 hidden neurons
w_input_hidden = np.random.uniform(-1, 1, (2, 2))
b_hidden = np.random.uniform(-1, 1, (1, 2))

# 2 hidden neurons → 1 output neuron
w_hidden_output = np.random.uniform(-1, 1, (2, 1))
b_output = np.random.uniform(-1, 1, (1, 1))

learning_rate = 0.5
epochs = 10000

# -----------------------------
# Training using Backpropagation
# -----------------------------
for _ in range(epochs):
    # -------- Forward Pass --------
    hidden_input = np.dot(X, w_input_hidden) + b_hidden
    hidden_output = sigmoid(hidden_input)

    final_input = np.dot(hidden_output, w_hidden_output) + b_output
    final_output = sigmoid(final_input)

    # -------- Error Calculation --------
    error = y - final_output

    # -------- Backward Pass --------
    d_output = error * sigmoid_derivative(final_output)

    error_hidden = d_output.dot(w_hidden_output.T)
    d_hidden = error_hidden * sigmoid_derivative(hidden_output)

    # -------- Weight and Bias Update --------
    w_hidden_output += hidden_output.T.dot(d_output) * learning_rate
    b_output += np.sum(d_output, axis=0, keepdims=True) * learning_rate
    w_input_hidden += X.T.dot(d_hidden) * learning_rate
    b_hidden += np.sum(d_hidden, axis=0, keepdims=True) * learning_rate
# -----------------------------
# Testing the Trained Network
# -----------------------------
print("XOR Output after Training:")
for i in range(len(X)):
    hidden_input = np.dot(X[i], w_input_hidden) + b_hidden
    hidden_output = sigmoid(hidden_input)
    final_input = np.dot(hidden_output, w_hidden_output) + b_output
    final_output = sigmoid(final_input)

    print(f"Input: {X[i]} -> Output: {round(final_output[0][0])}")
