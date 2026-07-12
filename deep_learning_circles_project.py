"""Deep Learning Classification of Two Noisy Circles.

Extracted from the original Jupyter notebook and organised as a Python script.
The script compares TensorFlow MLP architectures and PyTorch optimizers.
"""


# ============================================================
# Notebook code cell 1
# ============================================================

# Import the libraries we need
import numpy as np                  # Used for mathematical operations and random number generation
import matplotlib.pyplot as plt     # Used for plotting the dataset

# Fix the random seed so that every execution produces the same dataset
np.random.seed(42)

# Number of points to generate for each class
n_points = 200



# Generate Class 0 (radius = 1)


# Generate 200 random angles between 0 and 2π
theta0 = np.random.uniform(0, 2*np.pi, n_points)

# Generate Gaussian noise with mean 0 and standard deviation 0.1
# This makes the circle slightly imperfect
epsilon0 = np.random.normal(0, 0.1, n_points)

# Radius of each point = 1 + small random noise
r0 = 1 + epsilon0

# Convert polar coordinates (radius, angle)
# into Cartesian coordinates (x,y)
x0 = r0 * np.cos(theta0)
y0 = r0 * np.sin(theta0)


# ===========================
# Generate Class 1 (radius = 3)
# ===========================

# Random angles
theta1 = np.random.uniform(0, 2*np.pi, n_points)

# Gaussian noise
epsilon1 = np.random.normal(0, 0.1, n_points)

# Radius = 3 + noise
r1 = 3 + epsilon1

# Convert polar coordinates to Cartesian coordinates
x1 = r1 * np.cos(theta1)
y1 = r1 * np.sin(theta1)


# ===========================
# Build the input dataset X
# ===========================

# column_stack combines x and y into two columns:
# [[x1,y1],
#  [x2,y2],
#  ...]
#
# vstack puts the two classes one below the other.

X = np.vstack([
    np.column_stack([x0, y0]),
    np.column_stack([x1, y1])
])


# ===========================
# Build the labels y
# ===========================

# The first 200 samples belong to class 0
# The next 200 samples belong to class 1

y = np.hstack([
    np.zeros(n_points),
    np.ones(n_points)
])


# Display the shape of the dataset
print(X.shape)      # (400,2)
print(y.shape)      # (400,)


# ============================================================
# Notebook explanation 2
# ============================================================

# Gaussian noise is a random perturbation added to the radius of each point to simulate real-world imperfections. The noise follows a normal distribution with mean 0 and standard deviation 0.1, so most points remain close to their original radius while introducing slight variations that make the dataset more realistic and improve the robustness of the neural network training.


# ============================================================
# Notebook code cell 3
# ============================================================

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Build the neural network
model = Sequential()

# Input layer + Hidden layer 1
model.add(Dense(16, activation='relu', input_shape=(2,)))

# Hidden layer 2
model.add(Dense(8, activation='relu'))

# Output layer
model.add(Dense(1, activation='sigmoid'))


# ============================================================
# Notebook code cell 4
# ============================================================

# Compile the model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)


# ============================================================
# Notebook code cell 5
# ============================================================

history = model.fit(
    X,
    y,
    epochs=100,
    batch_size=16,
    validation_split=0.2,
    verbose=1
)


# ============================================================
# Notebook code cell 6
# ============================================================

# Evaluate the model on all the data
loss, accuracy = model.evaluate(X, y)

print("Loss:", loss)
print("Accuracy:", accuracy)


# ============================================================
# Notebook explanation 7
# ============================================================

# The model achieved 100% accuracy, which means it correctly classified all points from the two classes. This result is expected because the two circles are clearly separated: Class 0 is around radius 1 and Class 1 is around radius 3. The MLP was able to learn a circular decision boundary between the inner circle and the outer circle.


# ============================================================
# Notebook code cell 8
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

# Create a grid covering the whole plane
xx, yy = np.meshgrid(
    np.linspace(-4, 4, 300),
    np.linspace(-4, 4, 300)
)

# Convert the grid into a list of (x,y) coordinates
grid = np.c_[xx.ravel(), yy.ravel()]

# Predict the class probability for every point
Z = model.predict(grid)

# Convert predictions into the shape of the grid
Z = Z.reshape(xx.shape)

# Draw the decision boundary
plt.figure(figsize=(8,8))

plt.contourf(xx, yy, Z, levels=50, alpha=0.5)

# Plot the original dataset
plt.scatter(X[y==0,0], X[y==0,1], label="Class 0")
plt.scatter(X[y==1,0], X[y==1,1], label="Class 1")

plt.xlabel("x")
plt.ylabel("y")
plt.title("Decision Boundary")
plt.legend()
plt.axis("equal")
plt.show()


# ============================================================
# Notebook explanation 9
# ============================================================

# 1. What is the role of the two hidden layers in this problem?
#
# The hidden layers allow the neural network to learn complex relationships between the input variables x and y. Instead of making a simple linear separation, they transform the input data into more meaningful representations, enabling the model to distinguish between the inner and outer circles. Without hidden layers, the network would not be able to learn this non-linear classification problem.


# ============================================================
# Notebook explanation 10
# ============================================================

# 2. Why is the ReLU activation function used in the hidden layers?
#
# ReLU (Rectified Linear Unit) introduces non-linearity into the network by returning zero for negative values and keeping positive values unchanged.
#
# ReLU(x)=max(0,x)
#
# It is widely used because it is computationally efficient, accelerates training, and helps reduce the vanishing gradient problem compared to older activation functions such as sigmoid or tanh.


# ============================================================
# Notebook explanation 11
# ============================================================

# 3. Why does the output layer use a sigmoid activation?
#
# The sigmoid activation converts the output into a value between 0 and 1, which can be interpreted as a probability.
#
# Sigmoid(x)=
# 1+e
# −x
# 1
# 	​
#
#
# Since this is a binary classification problem (Class 0 or Class 1), the sigmoid function is appropriate because values close to 0 indicate Class 0, while values close to 1 indicate Class 1.


# ============================================================
# Notebook explanation 12
# ============================================================

# 4. Is the model able to learn a circular decision boundary?
#
# Yes.
#
# The presence of two hidden layers with ReLU activations allows the MLP to approximate complex non-linear functions. As a result, it can successfully learn a circular decision boundary that separates the inner circle from the outer circle. In our experiment, the model achieved 100% classification accuracy, confirming that it correctly learned the circular separation.


# ============================================================
# Notebook code cell 13
# ============================================================

import time
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input

def build_model(hidden_layers=[16, 8], activation="relu"):
    model = Sequential()
    model.add(Input(shape=(2,)))

    # Add hidden layers
    for neurons in hidden_layers:
        model.add(Dense(neurons, activation=activation))

    # Output layer for binary classification
    model.add(Dense(1, activation="sigmoid"))

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ============================================================
# Notebook code cell 14
# ============================================================

experiments = {
    "Original model: 2 hidden layers ReLU": {
        "hidden_layers": [16, 8],
        "activation": "relu"
    },
    "One hidden layer removed": {
        "hidden_layers": [16],
        "activation": "relu"
    },
    "ReLU replaced by tanh": {
        "hidden_layers": [16, 8],
        "activation": "tanh"
    },
    "More neurons": {
        "hidden_layers": [64, 32],
        "activation": "relu"
    }
}

results = {}

for name, config in experiments.items():
    print("\nTraining:", name)

    model = build_model(
        hidden_layers=config["hidden_layers"],
        activation=config["activation"]
    )

    start_time = time.time()

    history = model.fit(
        X,
        y,
        epochs=100,
        batch_size=16,
        validation_split=0.2,
        verbose=0
    )

    training_time = time.time() - start_time

    loss, accuracy = model.evaluate(X, y, verbose=0)

    results[name] = {
        "model": model,
        "history": history,
        "loss": loss,
        "accuracy": accuracy,
        "training_time": training_time
    }

    print("Accuracy:", accuracy)
    print("Training time:", training_time)


# ============================================================
# Notebook explanation 15
# ============================================================

# 5. What happens if one hidden layer is removed?
#
# Removing one hidden layer did not reduce the classification accuracy, which remained at 100%. This indicates that a single hidden layer has enough capacity to solve this relatively simple classification problem. However, for more complex datasets, additional hidden layers may be necessary to learn more complicated patterns.


# ============================================================
# Notebook explanation 16
# ============================================================

# 6. What happens if ReLU is replaced by tanh?
#
# The tanh activation function outputs values between -1 and 1.
#
# Replacing ReLU with tanh did not affect the final classification accuracy, as both models reached 100%. For this simple dataset, both activation functions are capable of learning the circular decision boundary. On more complex deep networks, ReLU is generally preferred because it reduces the vanishing gradient problem and often converges more efficiently.


# ============================================================
# Notebook explanation 17
# ============================================================

# 7. What happens if the number of neurons is significantly increased?
#
# Increasing the number of neurons did not improve the classification accuracy, which remained at 100%. However, the training time increased slightly due to the larger number of parameters. This suggests that the original architecture was already sufficient for this problem, and adding more neurons only increased computational complexity without improving the results.


# ============================================================
# Notebook code cell 18
# ============================================================

import torch
import torch.nn as nn
import torch.optim as optim
import time

# Convert NumPy data to PyTorch tensors
X_torch = torch.tensor(X, dtype=torch.float32)
y_torch = torch.tensor(y, dtype=torch.float32).view(-1, 1)

# Define the MLP
class MLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(2, 16),   # input layer: x,y -> 16 neurons
            nn.ReLU(),          # activation
            nn.Linear(16, 8),   # hidden layer: 16 -> 8 neurons
            nn.ReLU(),          # activation
            nn.Linear(8, 1),    # output layer: 8 -> 1 neuron
            nn.Sigmoid()        # probability between 0 and 1
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# Notebook code cell 19
# ============================================================

model_adam = MLP()

criterion = nn.BCELoss()
optimizer = optim.Adam(model_adam.parameters(), lr=0.01)

start_time = time.time()

for epoch in range(100):
    # Forward pass: make predictions
    outputs = model_adam(X_torch)

    # Compute the error
    loss = criterion(outputs, y_torch)

    # Reset old gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update weights
    optimizer.step()

training_time_adam = time.time() - start_time

# Accuracy
with torch.no_grad():
    predictions = model_adam(X_torch)
    predicted_classes = (predictions >= 0.5).float()
    accuracy_adam = (predicted_classes == y_torch).float().mean()

print("Adam Accuracy:", accuracy_adam.item())
print("Adam Training time:", training_time_adam)


# ============================================================
# Notebook code cell 20
# ============================================================

model_sgd = MLP()

criterion = nn.BCELoss()
optimizer = optim.SGD(model_sgd.parameters(), lr=0.01)

start_time = time.time()

for epoch in range(100):
    outputs = model_sgd(X_torch)
    loss = criterion(outputs, y_torch)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

training_time_sgd = time.time() - start_time

with torch.no_grad():
    predictions = model_sgd(X_torch)
    predicted_classes = (predictions >= 0.5).float()
    accuracy_sgd = (predicted_classes == y_torch).float().mean()

print("SGD Accuracy:", accuracy_sgd.item())
print("SGD Training time:", training_time_sgd)


# ============================================================
# Notebook explanation 21
# ============================================================

# Question 2
#
# In the PyTorch implementation, Adam achieved 100% accuracy in approximately 0.21 seconds, while SGD reached only 50% accuracy after 100 epochs. This shows that Adam converges much faster and is more effective for this problem with the chosen hyperparameters. SGD would require more epochs or a different learning rate to achieve similar performance.
