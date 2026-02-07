import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import numpy as np


def visualize_state_trajectory(world_model, output_path='state_trajectory.png'):
    pca = PCA(n_components=2)
    states_2d = pca.fit_transform(world_model.states)
    
    plt.figure(figsize=(12, 6))
    plt.plot(states_2d[:, 0], states_2d[:, 1], 'b-', alpha=0.3)
    plt.scatter(states_2d[:, 0], states_2d[:, 1], 
                c=world_model.timestamps, cmap='viridis', s=20)
    
    for idx, mag in world_model.transitions[:5]:
        plt.scatter(states_2d[idx, 0], states_2d[idx, 1], 
                   c='red', s=200, marker='*', edgecolors='black')
        plt.annotate(f'{world_model.timestamps[idx]:.1f}s', 
                    (states_2d[idx, 0], states_2d[idx, 1]))
    
    plt.colorbar(label='Time (seconds)')
    plt.xlabel('State Dimension 1')
    plt.ylabel('State Dimension 2')
    plt.title('Video State Trajectory (2D projection)')
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved visualization to {output_path}")
    return output_path


def visualize_transitions(world_model, output_path='transitions.png'):
    transition_times = [world_model.timestamps[idx] for idx, _ in world_model.transitions[:10]]
    transition_mags = [mag for _, mag in world_model.transitions[:10]]
    
    plt.figure(figsize=(10, 5))
    plt.bar(range(len(transition_times)), transition_mags)
    plt.xlabel('Transition Index')
    plt.ylabel('Magnitude')
    plt.title('Top 10 State Transitions')
    plt.xticks(range(len(transition_times)), 
               [f'{t:.1f}s' for t in transition_times], 
               rotation=45)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved transitions to {output_path}")
    return output_path
