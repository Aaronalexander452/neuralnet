# Resonant Spiking Neural Network with FORCE Learning

This project implements a biologically-plausible resonant spiking neural network using the Izhikevich neuron model. The network is trained using the FORCE (First-Order Reduced and Controlled Error) learning algorithm, a technique from reservoir computing, to generate a target 0.1 Hz sine wave.

This implementation serves as a practical example of building and debugging complex dynamical systems in neuroscience, starting from a simple "garage build" concept and evolving it into a robust, working model based on deep technical critiques.

## Key Concepts Demonstrated

*   **Izhikevich Neuron Model**: A computationally efficient, two-dimensional model that can reproduce a wide variety of spiking behaviors observed in biological neurons.
*   **Reservoir Computing**: A framework where a fixed, recurrent neural network (the "reservoir") with rich, chaotic dynamics is used to project inputs into a high-dimensional space. A simple readout layer is then trained to perform a specific task.
*   **FORCE Learning**: A supervised learning algorithm for training the readout weights of a reservoir computer in real-time using Recursive Least Squares (RLS).
*   **Dynamical Systems Debugging**: The project showcases a realistic debugging process, including:
    *   Identifying and fixing a critical bug in the Euler integration of the neuron model.
    *   Overcoming the "quiescence trap" (a "dead reservoir") by injecting dynamic noise and tuning network parameters to operate at the "edge of chaos."
    *   Implementing a washout period to allow network dynamics to stabilize before training begins.

## Visualization Metrics

The primary success metric is the ability of the network's output to track the target sine wave after a brief training period. The plot below shows the final performance of the trained network.

![FORCE Learning Results](training_results.png)

As shown, after an initial washout period of 1 second, the network's output (orange) quickly converges and accurately tracks the target 0.1 Hz sine wave (blue).

## Project Structure

*   `resonant_network.py`: The "Brain" — Defines the `ResonantNetwork` class, which includes the Izhikevich neuron dynamics and the RLS update rule for FORCE learning.
*   `train_resonant_network.py`: The "Teacher" — A script to train the network. It includes the target signal generation, training loop, and visualization logic.
*   `xor_neural_network.py`: A basic "Hello World" perceptron for the XOR logic gate, used as an initial exercise.
*   `requirements.txt`: Specifies the necessary Python dependencies (`numpy`, `matplotlib`).
*   `training_results.png`: The "Evidence" — The plot of the final, successful training run.

## Setup and Usage

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd <repository_directory>
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the training script:**
    ```bash
    python3 train_resonant_network.py
    ```

    This will run the simulation and regenerate the `training_results.png` file.
