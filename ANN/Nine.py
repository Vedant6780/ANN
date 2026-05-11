import numpy as np


# Sign activation function
def sign(x):
    return np.where(x >= 0, 1, -1)


# 4 bipolar vectors
patterns = np.array([[1, -1, 1, -1], [-1, 1, -1, 1], [1, 1, -1, -1], [-1, -1, 1, 1]])


# Initialize weight matrix
n = patterns.shape[1]

W = np.zeros((n, n))


# Train Hopfield Network
for p in patterns:
    W += np.outer(p, p)


# Remove self-connections
np.fill_diagonal(W, 0)

print("Weight Matrix:\n")
print(W)


# Test with noisy input
test = np.array([1, -1, 1, 1])

print("\nNoisy Input:")
print(test)


# Recall process
output = sign(np.dot(W, test))

print("\nRecovered Pattern:")
print(output)
