import numpy as np
import matplotlib.pyplot as plt

def simulate_star_cluster(num_stars=100, time_steps=100, dt=0.1, G=1.0):
    """
    Simulates the gravitational interactions of a star cluster using NumPy.

    Args:
        num_stars (int): The number of stars in the cluster.
        time_steps (int): The number of time steps to simulate.
        dt (float): The time step size.
        G (float): The gravitational constant.

    Returns:
        tuple: A tuple containing the positions and velocities of the stars over time.
    """

    # Initialize star positions and velocities randomly
    positions = np.random.rand(num_stars, 2) * 10  # Positions in 2D space
    velocities = np.random.randn(num_stars, 2) * 0.1  # Velocities in 2D space
    masses = np.random.rand(num_stars) * 5 + 1 # Masses between 1 and 6

    # Store positions and velocities over time
    positions_history = np.zeros((time_steps, num_stars, 2))
    velocities_history = np.zeros((time_steps, num_stars, 2))

    for t in range(time_steps):
        # Calculate gravitational forces
        forces = np.zeros((num_stars, 2))
        for i in range(num_stars):
            for j in range(num_stars):
                if i != j:
                    r = positions[j] - positions[i]
                    dist = np.linalg.norm(r)
                    force_magnitude = G * masses[i] * masses[j] / (dist**2 + 0.01) # Softening to avoid singularities
                    force_direction = r / dist
                    forces[i] += force_magnitude * force_direction

        # Update velocities and positions
        accelerations = forces / masses[:, np.newaxis]
        velocities += accelerations * dt
        positions += velocities * dt

        # Store current positions and velocities
        positions_history[t] = positions
        velocities_history[t] = velocities

    return positions_history, velocities_history

if __name__ == "__main__":
    # Simulate the star cluster
    positions_history, velocities_history = simulate_star_cluster(num_stars=50, time_steps=100, dt=0.05)

    # Plot the star cluster's evolution
    fig, ax = plt.subplots()
    for t in range(0, positions_history.shape[0], 5):  # Plot every 5th time step
        ax.clear()
        ax.scatter(positions_history[t, :, 0], positions_history[t, :, 1], s=5)
        ax.set_xlim(-5, 15)
        ax.set_ylim(-5, 15)
        ax.set_xlabel("X Position")
        ax.set_ylabel("Y Position")
        ax.set_title(f"Star Cluster Simulation (Time Step {t})")
        plt.pause(0.1)

    plt.show()