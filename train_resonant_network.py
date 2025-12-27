import numpy as np
import matplotlib.pyplot as plt
from resonant_network import ResonantNetwork

# 1. Setup Simulation
dt = 0.001  # Simulation timestep (in seconds)
sim_time = 10.0  # Total simulation time (in seconds)
n_steps = int(sim_time / dt)
time = np.arange(n_steps) * dt

# 2. Create Target Signal (0.1 Hz Sine Wave)
freq = 0.1  # Hz
target_signal = np.sin(2 * np.pi * freq * time)

# 3. Initialize Network and Storage
net = ResonantNetwork(n_neurons=1000) # Using more neurons for better learning capacity
output_signal = np.zeros(n_steps)
z_prev = 0.0 # Initial feedback is zero

# 4. Training Loop (FORCE Learning)
washout_steps = int(1.0 / dt) # 1 second washout

for i in range(n_steps):
    # Inject dynamic noise with a positive bias to ensure activity
    I_ext = np.random.normal(10, 15)

    # Run one step of the network simulation
    spikes, r = net.step(I_ext, z_prev=z_prev, dt=dt)

    # Calculate the network output (readout)
    z = np.dot(net.w_out, r)
    z_prev = z # Update feedback for the next step
    output_signal[i] = z

    # Update weights only after the washout period
    if i > washout_steps and i % 2 == 0:
        net.train_step(z, target_signal[i])

# 5. Plotting Results
plt.figure(figsize=(12, 6))
plt.title("FORCE Learning of a 0.1 Hz Sine Wave")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.plot(time, target_signal, label="Target Signal", linestyle="--")
plt.plot(time, output_signal, label="Network Output")
plt.legend()
plt.grid(True)
plt.savefig("training_results.png")

print("Training complete. Plot saved to training_results.png")
