import numpy as np
import random
from tqdm import tqdm

# ==========================================
# 1. Core parameters (Experimental Group: Decay)
# ==========================================
n_episodes = 15000
n_steps = 100
gamma = 0.9

# --- Experimental variables: double decay ---
# Epsilon: 1.0 -> 0.01
epsilon_start = 1.0
epsilon_end = 0.01
epsilon_decay = 0.999  # controls decay speed

# Alpha: 0.1 -> 0.001 (start intentionally set near 0.1 to match Fixed group, but allowed to shrink)
alpha_start = 0.999       
alpha_end = 0.001
alpha_decay = 0.9995    # Alpha usually decays slower than or similar to Epsilon

# Initialization
epsilon = epsilon_start
alpha = alpha_start

# --- Economic and environment parameters (identical) ---
beta = 10
eps_A = 0.5
eps_p = -1.5
c = 2
penalty = -1_000_000

A_min, A_max = 0.0, 10.0
p_min, p_max = 0.1, 20.0 
n_A = 101 
n_p = 200 

A_values = np.linspace(A_min, A_max, n_A)
p_values = np.linspace(p_min, p_max, n_p)

actions = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1)]
num_actions = len(actions)

Q_table = np.zeros((n_A, n_p, num_actions))

# --- Termination conditions (identical) ---
eps_pi_threshold = 1e-4      
stop_delta_q_threshold = 5e-3 # same threshold
stable_episodes_req = 50     
min_episodes_run = 3000      

# Data recording
history_profit = []
history_delta_q = []
history_best_A = []
history_best_p = []
history_params = [] # additional recording of parameter changes

def get_reward(A, p):
    if A < 0 or p <= 0: return penalty
    Q = beta * (A ** eps_A) * (p ** eps_p)
    pi = (p - c) * Q - A
    return pi

# ==========================================
# 2. Training loop
# ==========================================
stable_count = 0
prev_best_profit = -np.inf

progress_bar = tqdm(range(n_episodes), desc="[Decay] Training")

for episode in progress_bar:
    
    A_idx = random.randint(0, n_A - 1)
    p_idx = random.randint(0, n_p - 1)
    
    delta_sum = 0.0
    update_count = 0
    
    for step in range(n_steps):
        # Policy: variable epsilon
        if random.uniform(0, 1) < epsilon:
            action_index = random.randint(0, num_actions - 1)
        else:
            action_index = np.argmax(Q_table[A_idx, p_idx])
            
        dA, dp = actions[action_index]
        new_A_idx = max(0, min(n_A - 1, A_idx + dA))
        new_p_idx = max(0, min(n_p - 1, p_idx + dp))
        
        reward = get_reward(A_values[new_A_idx], p_values[new_p_idx])
        
        # Update: variable alpha (use current alpha)
        old_q = Q_table[A_idx, p_idx, action_index]
        best_next = np.max(Q_table[new_A_idx, new_p_idx])
        td_target = reward + gamma * best_next
        
        Q_table[A_idx, p_idx, action_index] += alpha * (td_target - old_q)
        
        delta_sum += abs(Q_table[A_idx, p_idx, action_index] - old_q)
        update_count += 1
        A_idx, p_idx = new_A_idx, new_p_idx
        
    # --- Apply parameter decay ---
    if epsilon > epsilon_end: epsilon *= epsilon_decay
    if alpha > alpha_end: alpha *= alpha_decay
        
    # --- Logging and convergence check ---
    avg_delta_q = delta_sum / max(1, update_count)
    
    best_idx_flat = np.argmax(np.max(Q_table, axis=2))
    best_A_i, best_p_i = np.unravel_index(best_idx_flat, (n_A, n_p))
    pi_best = get_reward(A_values[best_A_i], p_values[best_p_i])
    
    history_profit.append(pi_best)
    history_delta_q.append(avg_delta_q)
    history_best_A.append(A_values[best_A_i])
    history_best_p.append(p_values[best_p_i])
    history_params.append(alpha)
    
    progress_bar.set_description(f"π={pi_best:.2f}, ΔQ={avg_delta_q:.1e}, α={alpha:.3f}")
    
    if episode > min_episodes_run:
        profit_stable = abs(pi_best - prev_best_profit) < eps_pi_threshold
        q_stable = avg_delta_q < stop_delta_q_threshold 
        
        if profit_stable and q_stable:
            stable_count += 1
        else:
            stable_count = 0
            
        if stable_count >= stable_episodes_req:
            print(f"\n*** [Decay] Convergence reached at Episode {episode} ***")
            print(f"Reason: profit stable and ΔQ({avg_delta_q:.5f}) < {stop_delta_q_threshold}")
            break
            
    prev_best_profit = pi_best

print(f"Final result: A={history_best_A[-1]:.3f}, p={history_best_p[-1]:.3f}, π={history_profit[-1]:.4f}")


# ==========================================
# 3. Visualization and plotting
# ==========================================
import matplotlib.pyplot as plt

print("\nPlotting [Decay] results...")
plt.figure(figsize=(15, 10))

# 1. Profit
plt.subplot(2, 2, 1)
plt.plot(history_profit, color='purple')
plt.title(f'[Decay] Profit (Final: {history_profit[-1]:.4f})')
plt.grid(True)

# 2. Delta Q (Log Scale)
plt.subplot(2, 2, 2)
plt.plot(history_delta_q, color='orange', linewidth=0.5, label='Delta Q')
# Plot alpha's downward trend for comparison (using secondary axis or scaling)
plt.yscale('log')
plt.title('[Decay] Delta Q (Log Scale)')
plt.axhline(y=stop_delta_q_threshold, color='r', linestyle='--', label='Stop Threshold')
plt.legend()
plt.grid(True)

# 3. A Trajectory
plt.subplot(2, 2, 3)
plt.plot(history_best_A, color='green')
plt.title(f'[Decay] Best A (Final: {history_best_A[-1]:.2f})')
plt.grid(True)

# 4. p Trajectory
plt.subplot(2, 2, 4)
plt.plot(history_best_p, color='red')
plt.title(f'[Decay] Best p (Final: {history_best_p[-1]:.2f})')
plt.grid(True)

plt.tight_layout()
plt.show()
"""Run Case i: one integrated firm chooses price and advertising."""

from persuasive_ads.cli import main


if __name__ == "__main__":
    import sys

    raise SystemExit(main(["--case", "case_i", *sys.argv[1:]]))
