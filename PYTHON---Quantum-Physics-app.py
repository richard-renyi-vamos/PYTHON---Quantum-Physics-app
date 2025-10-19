import numpy as np
import matplotlib.pyplot as plt

# --- Configuration for the 1D Potential Well ---
# The length of the box (L) in arbitrary units.
L = 1.0 
# Number of points for plotting resolution
NUM_POINTS = 500
# Define the x-axis domain from 0 to L
x = np.linspace(0, L, NUM_POINTS)

def particle_in_a_box(n, x, L):
    """
    Calculates the normalized wave function (Psi_n(x)) for the 
    n-th energy state of a particle in a 1D infinite potential well.
    
    The formula is: Psi_n(x) = sqrt(2/L) * sin(n * pi * x / L)

    Args:
        n (int): The principal quantum number (n = 1, 2, 3, ...)
        x (np.array): Array of spatial points (position).
        L (float): Length of the potential well.
        
    Returns:
        np.array: The wave function values Psi_n(x).
    """
    if n <= 0:
        raise ValueError("Quantum number 'n' must be a positive integer (1, 2, 3, ...)")
        
    # Normalization constant
    A = np.sqrt(2.0 / L)
    
    # Wave function calculation
    psi_n = A * np.sin(n * np.pi * x / L)
    
    return psi_n

def plot_quantum_states(states_to_plot):
    """
    Plots the wave function and the probability density for a list of quantum states.
    
    Args:
        states_to_plot (list of int): List of quantum numbers (n) to visualize.
    """
    
    fig, axes = plt.subplots(len(states_to_plot), 2, figsize=(10, 3 * len(states_to_plot)))
    
    fig.suptitle(f"Quantum Particle in a 1D Box (Length L={L})", fontsize=16, y=1.02)
    
    # Ensure axes is always a 2D array, even if only one state is plotted
    if len(states_to_plot) == 1:
        axes = np.expand_dims(axes, axis=0)

    for i, n in enumerate(states_to_plot):
        # 1. Calculate the wave function
        psi_n = particle_in_a_box(n, x, L)
        
        # 2. Calculate the probability density (Psi_n(x))^2
        prob_density = psi_n**2

        # --- Plot Wave Function (Left Column) ---
        ax_psi = axes[i, 0]
        ax_psi.plot(x, psi_n, label=r'$\Psi_n(x)$', color='darkblue', linewidth=2)
        ax_psi.axhline(0, color='gray', linewidth=0.5, linestyle='--')
        ax_psi.set_title(f'State n={n}: Wave Function $\Psi_{n}(x)$')
        ax_psi.set_xlabel('Position x')
        ax_psi.set_ylabel('Amplitude')
        ax_psi.set_xlim(0, L)
        ax_psi.set_ylim(-np.sqrt(2/L) * 1.1, np.sqrt(2/L) * 1.1)
        ax_psi.grid(True, linestyle=':', alpha=0.6)

        # --- Plot Probability Density (Right Column) ---
        ax_prob = axes[i, 1]
        ax_prob.plot(x, prob_density, label=r'$|\Psi_n(x)|^2$', color='darkred', linewidth=2)
        # Fill the area under the curve to represent probability
        ax_prob.fill_between(x, prob_density, color='darkred', alpha=0.3)
        ax_prob.set_title(f'State n={n}: Probability Density $|\Psi_{n}(x)|^2$')
        ax_prob.set_xlabel('Position x')
        ax_prob.set_ylabel('Probability Density')
        ax_prob.set_xlim(0, L)
        ax_prob.set_ylim(0, np.max(prob_density) * 1.1)
        ax_prob.grid(True, linestyle=':', alpha=0.6)
        
    # Adjust layout to prevent overlap
    plt.tight_layout(rect=[0, 0.03, 1, 0.98])
    plt.show()

if __name__ == "__main__":
    # Define which quantum states (n) you want to visualize
    desired_states = [1, 2, 3] 
    
    print(f"Simulating the first {len(desired_states)} quantum states (n={desired_states}) for a particle in a box.")
    print("A plot showing the wave function (left) and probability density (right) will be generated.")
    
    # Execute the plotting function
    plot_quantum_states(desired_states)

    print("\nSimulation complete. Note how the number of nodes (zeros) in the wave function")
    print("increases with the quantum number 'n', and the probability density shifts.")

