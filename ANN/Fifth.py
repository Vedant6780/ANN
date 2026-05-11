import numpy as np


# -----------------------------
# Sign activation function
# -----------------------------
def sign(x):
    return np.where(x >= 0, 1, -1)


# -----------------------------
# Define two pairs of bipolar vectors
# -----------------------------
# Layer X vectors
X = np.array([[1, -1, 1], [-1, 1, -1]])
# Layer Y vectors
Y = np.array([[1, 1], [-1, -1]])
# -----------------------------
# Initialize Weight Matrix
# -----------------------------
W = np.zeros((X.shape[1], Y.shape[1]))
# -----------------------------
# Hebbian Learning Rule
# W = sum of outer products
# -----------------------------
for x, y in zip(X, Y):
    W += np.outer(x, y)

print("Weight Matrix after Training:")
print(W)
# -----------------------------
# Forward Recall (X → Y)
# -----------------------------
print("\nForward Recall (X → Y):")
for x in X:
    y_out = sign(np.dot(x, W))
    print(f"Input X: {x} -> Recalled Y: {y_out}")
# -----------------------------
# Backward Recall (Y → X)
# -----------------------------
print("\nBackward Recall (Y → X):")
for y in Y:
    x_out = sign(np.dot(y, W.T))
    print(f"Input Y: {y} -> Recalled X: {x_out}")
