import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Parameters
d = 0.1   # damping coefficient
u = 0.0   # control input (you can make this a function of time too)

# Dynamics of the inverted pendulum
def pendulum_dynamics(t, x):
    x1, x2 = x
    dx1 = x2
    dx2 = -np.sin(x1) - d*x2 + u
    return [dx1, dx2]

# Initial conditions: [angle, angular velocity]
x0 = [0.5, 0.0]   # start with small angle (rad), no velocity

# Time span
t_span = (0, 20)   # simulate for 20 seconds
t_eval = np.linspace(t_span[0], t_span[1], 1000)

# Solve ODE
sol = solve_ivp(pendulum_dynamics, t_span, x0, t_eval=t_eval)

# Plot results
plt.figure(figsize=(10,5))

plt.subplot(2,1,1)
plt.plot(sol.t, sol.y[0], label=r"$x_1$ (angle)")
plt.xlabel("Time [s]")
plt.ylabel("Angle (rad)")
plt.grid(True)
plt.legend()

plt.subplot(2,1,2)
plt.plot(sol.t, sol.y[1], label=r"$x_2$ (angular velocity)", color="orange")
plt.xlabel("Time [s]")
plt.ylabel("Angular velocity (rad/s)")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()
