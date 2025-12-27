import numpy as np

# 1. Setup the Dataset (XOR Gate)
# Inputs: [0,0], [0,1], [1,0], [1,1]
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
# Expected Outputs: 0, 1, 1, 0
y = np.array([[0], [1], [1], [0]])

# 2. Activation Function & its Derivative
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# 3. Initialize Weights and Biases
input_layer_neurons = 2
hidden_layer_neurons = 3
output_neurons = 1

# Random weights initialization
weights_hidden = np.random.uniform(size=(input_layer_neurons, hidden_layer_neurons))
weights_output = np.random.uniform(size=(hidden_layer_neurons, output_neurons))

learning_rate = 0.5

# 4. Training Loop
for epoch in range(10000):
    # Forward Pass
    hidden_layer_input = np.dot(X, weights_hidden)
    hidden_layer_activation = sigmoid(hidden_layer_input)

    output_layer_input = np.dot(hidden_layer_activation, weights_output)
    predicted_output = sigmoid(output_layer_input)

    # 5. Backpropagation
    # Calculate Error
    error = y - predicted_output

    # Gradient for Output Layer
    d_predicted_output = error * sigmoid_derivative(predicted_output)

    # Gradient for Hidden Layer
    error_hidden_layer = d_predicted_output.dot(weights_output.T)
    d_hidden_layer = error_hidden_layer * sigmoid_derivative(hidden_layer_activation)

    # 6. Updating Weights
    weights_output += hidden_layer_activation.T.dot(d_predicted_output) * learning_rate
    weights_hidden += X.T.dot(d_hidden_layer) * learning_rate

print("Predictions after training:")
print(predicted_output)
