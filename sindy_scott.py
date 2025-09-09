# sindy_custom_system.py

import pandas as pd
import pysindy as ps
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from sklearn.metrics import mean_squared_error

# -------------------------
# Step 1: Load the CSV data
# -------------------------
# Your CSV should have columns: time, x, y, z
data = pd.read_csv('custom_system_data.csv')  # <-- replace with your actual file

# Extract time and state variables
t = data['time'].values
X = data[['x', 'y', 'z']].values
dt = t[1] - t[0]

# -------------------------
# Step 2: Define SINDy model
# -------------------------
# Using polynomial features up to degree 3 since dynamics are quadratic
model = ps.SINDy(
    feature_library=ps.PolynomialLibrary(degree=3),
    optimizer=ps.STLSQ(threshold=0.3)
)

# -------------------------
# Step 3: Fit model
# -------------------------
model.fit(X, t=t)

# -------------------------
# Step 4: Print discovered equations
# -------------------------
print("Discovered equations:")
model.print()

# -------------------------
# Step 5: Simulate and compare
# -------------------------
X_sim = model.simulate(X[0], t)

# -------------------------
# Step 6: Error Metrics
# -------------------------
mse_x = mean_squared_error(X[:, 0], X_sim[:, 0])
mse_y = mean_squared_error(X[:, 1], X_sim[:, 1])
mse_z = mean_squared_error(X[:, 2], X_sim[:, 2])
total_mse = mean_squared_error(X, X_sim)

lse = np.sum((X - X_sim) ** 2)

itae = np.sum(t[:, None] * np.abs(X - X_sim), axis=0) * dt
itae_total = np.sum(itae)

print("\nError Metrics:")
print(f"MSE (x): {mse_x:.6f}")
print(f"MSE (y): {mse_y:.6f}")
print(f"MSE (z): {mse_z:.6f}")
print(f"Total MSE: {total_mse:.6f}")
print(f"LSE (Least Squares Estimation): {lse:.6f}")
print(f"ITAE (x): {itae[0]:.6f}")
print(f"ITAE (y): {itae[1]:.6f}")
print(f"ITAE (z): {itae[2]:.6f}")
print(f"Total ITAE: {itae_total:.6f}")

# -------------------------
# Step 7: Plot 3D trajectory
# -------------------------
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")

ax.plot(X[:, 0], X[:, 1], X[:, 2], label="True trajectory", color="blue", linewidth=1)
ax.plot(X_sim[:, 0], X_sim[:, 1], X_sim[:, 2], label="SINDy simulation", color="red", linestyle="--", linewidth=1)

ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
ax.set_title("Custom System: True vs SINDy Simulation")
ax.legend()

plt.show()