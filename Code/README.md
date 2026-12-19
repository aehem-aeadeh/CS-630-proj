# AI630 Project: Intelligent Autonomous Robot Navigation
**Course:** Robotics and Planning (AI630)  
**Domain:** $8 \times 8$ Grid-World Navigation using MDP Planning & Reinforcement Learning

---

## Requirements
- Python 3.8+
- `numpy`
- `matplotlib`
- `pygame` (for the interactive live simulator)

Install the required libraries:
```bash
pip install numpy matplotlib pygame
```

---

## Project Structure
```text
.
├── grid_env.py          # Task 1 & 2: 8x8 Grid World environment and MDP model (P, R, gamma)
├── mazes.py             # Maze difficulty presets (Easy, Medium, Hard) + BFS-verified random obstacle generator
├── planning.py          # Task 3: Value Iteration & Policy Iteration (with max_iterations & uniform random init)
├── rl_agents.py         # Task 4: Model-free Reinforcement Learning (Q-Learning & SARSA)
├── experiments.py       # Task 5 & 6: Multi-seed Experiments A, B, and C
├── interactive_sim.py   # Real-time Pygame simulator (Live Planning & RL visualization)
└── README.md            # Project documentation and run instructions
```

---

## How to Run
Run the scripts from the project directory in the following order:

1. **Task 1 & 2 — Environment & MDP Model (`grid_env.py`)**  
   Builds the $8 \times 8$ grid world, transition probabilities, and reward structure, and saves `task1_grid_environment.png`.
   ```bash
   python grid_env.py
   ```

2. **Maze Presets & Random Generator Check (`mazes.py`)**  
   Verifies that Easy (11 obs), Medium (14 obs), Hard (18 obs), and randomly generated mazes all have valid paths using BFS.
   ```bash
   python mazes.py
   ```

3. **Task 3 — Model-Based Planning (`planning.py`)**  
   Runs Value Iteration and Policy Iteration (starting from a uniform random policy of 25% per direction, with configurable `max_iterations`). Saves value/policy heatmaps at iterations `1`, `5`, and convergence, plus the optimal path.
   ```bash
   python planning.py
   ```

4. **Task 4 — Model-Free Reinforcement Learning (`rl_agents.py`)**  
   Trains Q-Learning (off-policy) and SARSA (on-policy) agents through environment interaction. Saves full Q-tables (`*.txt`), learned policy maps, and learning curves.
   ```bash
   python rl_agents.py
   ```

5. **Task 5 & 6 — Experiments A, B, and C (`experiments.py`)**  
   Runs multi-seed (5 seeds) evaluations comparing:
   - **Experiment A:** Planning (VI/PI) vs. Learning (Q-Learning/SARSA).
   - **Experiment B:** Exploration strategies ($\epsilon$-greedy constant vs. decaying) and effects of $\alpha$ and $\gamma$.
   - **Experiment C:** Simple vs. Complex (`HARD_OBSTACLES`) vs. Stochastic (20% slip) environments.  
   Saves all plots and `experiments_summary.txt`.
   ```bash
   python experiments.py
   ```

6. **Interactive Live Simulation (`interactive_sim.py`)**  
   Launches the real-time Pygame simulator with live Value/Policy Iteration updates and live RL training.
   ```bash
   python interactive_sim.py
   ```

---

## Interactive Simulator Controls
| Key | Action |
| :--- | :--- |
| `1` / `2` | Switch to **Q-Learning** / **SARSA** (Live Training) |
| `3` / `4` | Switch to **Value Iteration** / **Policy Iteration** (Live State-Value Updates) |
| `M` | Cycle Maze Difficulty: **Easy** $\rightarrow$ **Medium** $\rightarrow$ **Hard** |
| `G` | Generate **Random Obstacles** (guaranteed solvable via BFS) |
| `+` / `-` | Increase / Decrease **Max Iterations** for Planning |
| `N` | Step **1 iteration / move** manually (useful when paused) |
| `F` | **Fast-Forward** (+50 episodes in RL, or finish planning immediately) |
| `S` | Toggle **Deterministic** vs. **Stochastic (20% slip)** dynamics |
| `V` / `A` | Toggle **State Values $V(s)$** / **Policy Arrows** |
| `UP` / `DOWN` | Increase / Decrease simulation speed (FPS) |
| `SPACE` | Pause / Resume |
| `R` | Reset current mode |