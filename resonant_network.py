import numpy as np

class ResonantNetwork:
    def __init__(self, n_neurons=100):
        self.n = n_neurons
        # Izhikevich parameters for "Resonators"
        self.a = 0.1
        self.b = 0.20
        self.c = -55.0
        self.d = 2.0

        # State variables
        self.v = -65.0 * np.ones(n_neurons)
        self.u = self.b * self.v

        # Connectivity (Random Reservoir)
        g = 1.5 # Gain factor for chaos
        self.W_rec = np.random.normal(0, 0.1, (n_neurons, n_neurons))
        # Scale spectral radius to g
        self.W_rec *= g / np.max(np.abs(np.linalg.eigvals(self.W_rec)))

        # FORCE learning parameters
        self.w_out = np.zeros(n_neurons)
        self.w_fb = np.random.normal(0, 1, n_neurons) # Feedback weights
        self.P = np.eye(n_neurons) * 1.0  # Inverse correlation matrix

    def step(self, I_ext, z_prev=0.0, dt=0.001):
        # 1. Calculate Recurrent Input
        r = (self.v > 30).astype(float) # Firing rates
        I_rec = np.dot(self.W_rec, r)
        I_fb = z_prev * self.w_fb

        # Total input current
        I_total = I_ext + I_rec + I_fb

        # 3. Izhikevich Update (The Math)
        # Correct Euler integration with dt scaling
        self.v += dt * (0.04 * self.v**2 + 5 * self.v + 140 - self.u + I_total)
        self.u += dt * self.a * (self.b * self.v - self.u)

        # 4. Spike Handling
        spikes = self.v >= 30
        self.v[spikes] = self.c
        self.u[spikes] += self.d

        return spikes, r

    def train_step(self, z, target):
        r = (self.v > 30).astype(float)
        # Calculate error
        error = z - target

        # RLS update
        Pr = np.dot(self.P, r)
        self.P -= np.outer(Pr, Pr) / (1 + np.dot(r, Pr))
        self.w_out -= error * np.dot(self.P, r)

# Example usage:
net = ResonantNetwork(n_neurons=100)
z_prev = 0.0
for t in range(1000):
    spikes, r = net.step(I_ext=5.0, z_prev=z_prev) # Constant input stimulus
    z = np.dot(net.w_out, r)
    z_prev = z
    # In a real scenario, you would have a target and call train_step here
