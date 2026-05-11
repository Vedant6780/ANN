import numpy as np
import matplotlib.pyplot as plt
# Define the activation functions
def sigmoid(x):
 return 1 / (1 + np.exp(-x))
def relu(x):
 return np.maximum(0, x)
# Define the range of values
x = np.linspace(-10, 10, 1000)
# Plot Sigmoid
plt.plot(x, sigmoid(x), label="Sigmoid", color='r')
plt.title("Sigmoid Activation Function")
plt.grid(True)
plt.legend()
plt.show()
# Plot ReLU
plt.plot(x, relu(x), label="ReLU", color='g')
plt.title("ReLU Activation Function")
plt.grid(True)
plt.legend()
plt.show()
