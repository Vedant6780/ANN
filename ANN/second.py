import numpy as np
inputs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
outputs = np.array([0, 1, 0, 0])
W1 = 1
W2 = -1
bias = -0.5
def step_function(x):
 return 1 if x >= 0 else 0
print("Testing McCulloch-Pitts Neural Network for ANDNOT:")
for i in range(inputs.shape[0]):
 input = inputs[i]
net_input = input[0] * W1 + input[1] * W2 + bias
output = step_function(net_input)
print(f"Input: {input[0]} {input[1]} -> Output: {output}")