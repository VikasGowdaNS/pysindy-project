import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import pandas as pd   # for saving CSV

# ===== Parameters =====
a = 2.5
b = 1.5

# Time settings
t0 = 0
tf = 500        # increase for more detail
dt = 0.01
t_eval = np.arange(t0, tf, dt)

# Initial conditions
x0 = [0.1, 0.0, 0.0]

# ===== ODE function =====
def sprottC_ode(t, state, a, b):
    X, Y, Z = state
    dx = a * (Y - X)
    dy = X * Z
    dz = b - Y**2
    return [dx, dy, dz]

# ===== Solve ODE =====
sol = solve_ivp(
    sprottC_ode, 
    [t0, tf], 
    x0, 
    t_eval=t_eval, 
    args=(a, b),
    rtol=1e-8, atol=1e-10
)

x, y, z = sol.y
tn = sol.t

# Remove transient (drop first 10%)
cut = int(0.1 * len(tn))
x, y, z, tn = x[cut:], y[cut:], z[cut:], tn[cut:]

# ===== Select 200 evenly spaced samples =====
indices = np.linspace(0, len(tn)-1, 200, dtype=int)
x_sample, y_sample, z_sample, t_sample = x[indices], y[indices], z[indices], tn[indices]

# ===== Save to CSV =====
data = pd.DataFrame({
    "time": t_sample,
    "x": x_sample,
    "y": y_sample,
    "z": z_sample
})
data.to_csv("sprottC_data.csv", index=False)
print("✅ Saved 200 samples to sprottC_data.csv")

# ===== 3D Attractor Plot =====
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')
sc = ax.scatter(x, y, z, c=np.arange(len(tn)), cmap='turbo', s=1)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
ax.set_title(f"Sprott C attractor (a={a}, b={b})")
fig.colorbar(sc, ax=ax, label="time index (increasing)")
plt.show()

# ===== Phase-plane projections =====
fig, axs = plt.subplots(1, 3, figsize=(12, 4))
axs[0].plot(x, y, '.', markersize=0.5)
axs[0].set_xlabel("x")
axs[0].set_ylabel("y")
axs[0].set_title("x vs y")
axs[0].set_aspect('equal')

axs[1].plot(x, z, '.', markersize=0.5)
axs[1].set_xlabel("x")
axs[1].set_ylabel("z")
axs[1].set_title("x vs z")
axs[1].set_aspect('equal')

axs[2].plot(y, z, '.', markersize=0.5)
axs[2].set_xlabel("y")
axs[2].set_ylabel("z")
axs[2].set_title("y vs z")
axs[2].set_aspect('equal')

plt.tight_layout()
plt.show()
