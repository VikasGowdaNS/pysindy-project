# sindy_sprottC_lasso.py

import pandas as pd
import pysindy as ps
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

# -------------------------
# Step 1: Load the CSV data
# -------------------------
data = pd.read_csv("sprottC_data.csv")

# Extract time and state variables
t = data["time"].values
X = data[["x", "y", "z"]].values
dt = t[1] - t[0]  # timestep

# -------------------------
# Step 2: Preprocess (scaling helps SINDy)
# -------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------
# Step 3: Define SINDy model with Lasso optimizer
# -------------------------
model = ps.SINDy(
    feature_library=ps.PolynomialLibrary(degree=2),  # quadratic terms
    optimizer=ps.SINDyOptimizer(
        optimizer="lasso", alpha=0.001                # smaller alpha = less regularization
    ),
    differentiation_method=ps.FiniteDifference()
)

# -------------------------
# Step 4: Fit model
# -------------------------
model.fit(X_scaled, t=dt)

# -------------------------
# Step 5: Print discovered equations
# -------------------------
print("✅ Discovered equations for Sprott C system (scaled data, Lasso):")
model.print()

# -------------------------
# Step 6: Simulate and compare
# -------------------------
X_sim_scaled = model.simulate(X_scaled[0], t)
X_sim = scaler.inverse_transform(X_sim_scaled)  # back to original scale

# -------------------------
# Step 7: Error Metrics
# -------------------------
mse_x = mean_squared_error(X[:, 0], X_sim[:, 0])
mse_y = mean_squared_error(X[:, 1], X_sim[:, 1])
mse_z = mean_squared_error(X[:, 2], X_sim[:, 2])
total_mse = mean_squared_error(X, X_sim)

print("\n📊 Error Metrics:")
print(f"MSE (x): {mse_x:.6f}")
print(f"MSE (y): {mse_y:.6f}")
print(f"MSE (z): {mse_z:.6f}")
print(f"Total MSE: {total_mse:.6f}")

# -------------------------
# Step 8: 3D Trajectory Plot
# -------------------------
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")

ax.plot(X[:, 0], X[:, 1], X[:, 2], label="True trajectory", color="blue", linewidth=1)
ax.plot(X_sim[:, 0], X_sim[:, 1], X_sim[:, 2], label="SINDy simulation", color="red", linestyle="--", linewidth=1)

ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
ax.set_title("Sprott C System: True vs SINDy Simulation (3D Trajectory, Lasso)")
ax.legend()

plt.show()
