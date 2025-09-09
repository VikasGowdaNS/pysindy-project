# FROLS.py

import pandas as pd
import pysindy as ps
import matplotlib.pyplot as plt
from pysindy.optimizers import FROLS

# -------------------------
# Step 1: Load the CSV data
# -------------------------
data = pd.read_csv('lorenz_data.csv')  # replace with your actual CSV filename

# Extract time and state variables
t = data['time'].values
X = data[['x', 'y', 'z']].values  # states

# -------------------------
# Step 2: Define SINDy model with FROLS optimizer
# -------------------------
model = ps.SINDy(
    feature_library=ps.PolynomialLibrary(degree=2),
    optimizer=FROLS(
        normalize_columns=True,
        max_iter=1   # limit number of terms per equation
    )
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

plt.figure(figsize=(10,6))
plt.plot(t, X[:,0], label='x true')
plt.plot(t, X[:,1], label='y true')
plt.plot(t, X[:,2], label='z true')

plt.plot(t, X_sim[:,0], '--', label='x sim')
plt.plot(t, X_sim[:,1], '--', label='y sim')
plt.plot(t, X_sim[:,2], '--', label='z sim')

plt.xlabel('Time')
plt.ylabel('States')
plt.legend()
plt.title('True vs Simulated States (FROLS Optimizer)')
plt.show()
