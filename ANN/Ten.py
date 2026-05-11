import numpy as np

# Simple image (5x5)
image = np.array(
    [
        [1, 1, 1, 0, 0],
        [1, 1, 1, 0, 0],
        [1, 1, 1, 0, 0],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 1, 1],
    ]
)

# Simple filter/kernel
kernel = np.array([[1, 0], [0, -1]])

# Convolution operation
output = []

for i in range(image.shape[0] - 1):
    row = []

    for j in range(image.shape[1] - 1):

        region = image[i : i + 2, j : j + 2]

        value = np.sum(region * kernel)

        row.append(value)

    output.append(row)

output = np.array(output)

print("Input Image:\n")
print(image)

print("\nKernel:\n")
print(kernel)

print("\nFeature Map After Convolution:\n")
print(output)


# Simple object detection logic
if np.max(output) > 0:
    print("\nObject Detected")
else:
    print("\nNo Object Detected")
