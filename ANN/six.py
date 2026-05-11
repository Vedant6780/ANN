import numpy as np


def bipolar(x):
    return np.where(np.array(x) == 0, -1, 1)


def sign(x):
    return np.where(x >= 0, 1, -1)


# Digits 0-3 in 5x3 binary matrix
digits = {
    "0": [[1, 1, 1], [1, 0, 1], [1, 0, 1], [1, 0, 1], [1, 1, 1]],
    "1": [[0, 1, 0], [1, 1, 0], [0, 1, 0], [0, 1, 0], [1, 1, 1]],
    "2": [[1, 1, 1], [0, 0, 1], [1, 1, 1], [1, 0, 0], [1, 1, 1]],
    "3": [[1, 1, 1], [0, 0, 1], [0, 1, 1], [0, 0, 1], [1, 1, 1]],
}


# Flatten and convert to bipolar
X = []
Y = []

for idx, (digit, matrix) in enumerate(digits.items()):
    flat = [item for row in matrix for item in row]

    X.append(bipolar(flat))

    # One-hot label in bipolar form
    label = [-1] * len(digits)
    label[idx] = 1

    Y.append(np.array(label))


X = np.array(X)
Y = np.array(Y)


# Train with Hebbian learning: W = sum of outer products
W = np.zeros((X.shape[1], Y.shape[1]))

for x, y in zip(X, Y):
    W += np.outer(x, y)


print("Training completed.")


# Testing function
def test_digit(input_matrix):
    flat = [item for row in input_matrix for item in row]

    x = bipolar(flat)

    y_out = sign(np.dot(x, W))

    # Find which digit it most likely represents
    for i, y_label in enumerate(Y):
        if np.array_equal(y_out, y_label):
            return list(digits.keys())[i]

    return "Unknown"


# Try testing
print("\nTesting on digit '2':")

test_input = digits["2"]

print(f"Recognized as: {test_digit(test_input)}")


print("\nTesting on digit '1':")

test_input = digits["1"]

print(f"Recognized as: {test_digit(test_input)}")


# Example of noisy input (one bit flipped)
print("\nTesting on noisy digit '3':")

noisy_3 = [row[:] for row in digits["3"]]

noisy_3[2][1] = 0  # Introduce noise

print(f"Recognized as: {test_digit(noisy_3)}")
