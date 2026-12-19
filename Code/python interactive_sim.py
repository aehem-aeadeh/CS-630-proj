import sys
import pygame
import numpy as np
from grid_env import GridWorldEnv
from planning import value_iteration_step, policy_iteration_step
from rl_agents import choose_action
from mazes import MAZE_LEVELS, generate_random_obstacles

GRID_SIZE = 8
CELL_SIZE = 85
GRID_PX = GRID_SIZE * CELL_SIZE  # 680x680
PANEL_WIDTH = 340
WIDTH = GRID_PX + PANEL_WIDTH    # 1020
HEIGHT = GRID_PX                 # 680

BG_COLOR = (245, 247, 250)
PANEL_BG = (30, 34, 42)
GRID_LINE = (195, 202, 212)
START_COLOR = (76, 175, 80)
GOAL_COLOR = (33, 150, 243)
OBSTACLE_COLOR = (55, 62, 71)
ROBOT_COLOR = (231, 76, 60)
TRAIL_COLOR = (255, 193, 7)
ARROW_COLOR = (211, 47, 47)
TEXT_WHITE = (240, 244, 248)
TEXT_DARK = (25, 28, 34)
TEXT_MUTED = (165, 175, 190)
ACCENT_COLOR = (79, 195, 247)

MAZE_NAMES = ["Easy", "Medium", "Hard"]
SPEED_LEVELS = [2, 5, 10, 25, 60]
MAX_ITER_OPTIONS = [1, 3, 5, 10, 15, 20, 50, 100]


def value_to_heat_color(val, vmin=-10.0, vmax=100.0):
    t = max(0.0, min(1.0, (val - vmin) / (vmax - vmin)))
    if t < 0.5:
        u = t * 2.0
        r = int(252 + u * (115 - 252))
        g = int(250 + u * (198 - 250))
        b = int(214 + u * (205 - 214))
    else:
        u = (t - 0.5) * 2.0
        r = int(115 + u * (24 - 115))
        g = int(198 + u * (74 - 198))
        b = int(205 + u * (148 - 205))
    return (r, g, b)


class InteractiveSimulator:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("AI630 - Autonomous Robot Navigation Simulator")
        self.clock = pygame.time.Clock()

        self.font_title = pygame.font.SysFont("segoeui", 19, bold=True)
        self.font_text = pygame.font.SysFont("segoeui", 15)
        self.font_small = pygame.font.SysFont("segoeui", 13)
        self.font_cell = pygame.font.SysFont("segoeui", 15, bold=True)
        self.font_val = pygame.font.SysFont("segoeui", 13, bold=True)

        self.is_stochastic = False
        self.maze_idx = 0            # 0: Easy, 1: Medium, 2: Hard
        self.custom_random_obs = None
        self.mode = "Value Iteration"
        self.paused = False
        self.show_arrows = True
        self.show_values = True
        self.speed_idx = 2
        self.max_iter_idx = 5

        self.build_env_and_reset()

    @property
    def max_iterations(self):
        return MAX_ITER_OPTIONS[self.max_iter_idx]

    @property
    def current_maze_label(self):
        if self.custom_random_obs is not None:
            return f"Random ({len(self.custom_random_obs)} obs)"
        name = MAZE_NAMES[self.maze_idx]
        return f"{name} ({len(MAZE_LEVELS[name])} obs)"

    def build_env_and_reset(self):
        if self.custom_random_obs is not None:
            obs = self.custom_random_obs
        else:
            obs = MAZE_LEVELS[MAZE_NAMES[self.maze_idx]]

        self.env = GridWorldEnv(size=GRID_SIZE, is_stochastic=self.is_stochastic, custom_obstacles=obs)

        self.Q = np.zeros((self.env.n_states, self.env.n_actions))
        self.alpha = 0.1
        self.epsilon = 1.0
        self.epsilon_decay = 0.992
        self.min_epsilon = 0.05

        self.V = np.zeros(self.env.n_states)
        self.policy = np.zeros(self.env.n_states, dtype=int)
        self.policy_probs = np.full((self.env.n_states, self.env.n_actions), 1.0 / self.env.n_actions)
        self.plan_iter = 0
        self.plan_delta = 0.0
        self.plan_converged = False
        self.planning_phase = self.mode in ["Value Iteration", "Policy Iteration"]
        self.plan_frame_tick = 0

        self.episode = 1
        self.last_reward = 0.0
        self.last_steps = 0
        self.collision_flash = 0

        self.reset_episode()

    def reset_episode(self):
        self.state = self.env.reset()
        self.ep_reward = 0.0
        self.ep_steps = 0
        self.ep_collisions = 0
        self.trail = [self.env.state_to_pos(self.state)]

        if self.mode == "SARSA":
            self.curr_action = choose_action(self.Q, self.state, self.epsilon, self.env.n_actions)

    def step_planning_once(self):
        if not self.planning_phase:
            return

        if self.plan_iter >= self.max_iterations or self.plan_converged:
            self.planning_phase = False
            return

        if self.mode == "Value Iteration":
            self.V, self.policy, self.plan_delta = value_iteration_step(self.env, self.V)
            self.plan_iter += 1
            if self.plan_delta < 1e-6:
                self.plan_converged = True

        elif self.mode == "Policy Iteration":
            self.V, self.policy_probs, stable = policy_iteration_step(self.env, self.V, self.policy_probs)
            self.policy = np.argmax(self.policy_probs, axis=1)
            self.plan_iter += 1
            if stable:
                self.plan_converged = True

        if self.plan_converged or self.plan_iter >= self.max_iterations:
            self.planning_phase = False

    def step_once(self):
        if self.mode in ["Value Iteration", "Policy Iteration"] and self.planning_phase:
            ticks_per_iter = max(1, SPEED_LEVELS[self.speed_idx] // 2)
            self.plan_frame_tick += 1
            if self.plan_frame_tick >= ticks_per_iter:
                self.plan_frame_tick = 0
                self.step_planning_once()
            return

        if self.mode == "Q-Learning":
            action = choose_action(self.Q, self.state, self.epsilon, self.env.n_actions)
            next_state, reward, done = self.env.step(action)
            best_next_q = 0.0 if done else np.max(self.Q[next_state])
            self.Q[self.state, action] += self.alpha * (reward + self.env.gamma * best_next_q - self.Q[self.state, action])
            self.state = next_state

        elif self.mode == "SARSA":
            next_state, reward, done = self.env.step(self.curr_action)
            next_action = choose_action(self.Q, next_state, self.epsilon, self.env.n_actions)
            next_q = 0.0 if done else self.Q[next_state, next_action]
            self.Q[self.state, self.curr_action] += self.alpha * (reward + self.env.gamma * next_q - self.Q[self.state, self.curr_action])
            self.state = next_state
            self.curr_action = next_action

        else:
            action = self.policy[self.state]
            next_state, reward, done = self.env.step(action)
            self.state = next_state

        self.ep_reward += reward
        self.ep_steps += 1
        if reward == self.env.collision_penalty:
            self.ep_collisions += 1
            self.collision_flash = 4

        pos = self.env.state_to_pos(self.state)
        if not self.trail or self.trail[-1] != pos:
            self.trail.append(pos)

        if done or self.ep_steps >= 150:
            self.last_reward = self.ep_reward
            self.last_steps = self.ep_steps
            self.episode += 1
            if self.mode in ["Q-Learning", "SARSA"]:
                self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
            self.reset_episode()

    def fast_forward(self):
        if self.mode in ["Value Iteration", "Policy Iteration"]:
            while self.planning_phase:
                self.step_planning_once()
            return

        for _ in range(50):
            state = self.env.reset()
            ep_reward = 0.0
            action = choose_action(self.Q, state, self.epsilon, self.env.n_actions) if self.mode == "SARSA" else None
            for step in range(150):
                if self.mode == "Q-Learning":
                    action = choose_action(self.Q, state, self.epsilon, self.env.n_actions)
                    next_state, reward, done = self.env.step(action)
                    best_next_q = 0.0 if done else np.max(self.Q[next_state])
                    self.Q[state, action] += self.alpha * (reward + self.env.gamma * best_next_q - self.Q[state, action])
                    state = next_state
                else:
                    next_state, reward, done = self.env.step(action)
                    next_action = choose_action(self.Q, next_state, self.epsilon, self.env.n_actions)
                    next_q = 0.0 if done else self.Q[next_state, next_action]
                    self.Q[state, action] += self.alpha * (reward + self.env.gamma * next_q - self.Q[state, action])
                    state = next_state
                    action = next_action
                ep_reward += reward
                if done:
                    break
            self.last_reward = ep_reward
            self.last_steps = step + 1
            self.episode += 1
            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
        self.reset_episode()

    def draw_arrow(self, cx, cy, action, length=12, head=5, color=ARROW_COLOR):
        if action == 0:  # Up
            start, end = (cx, cy + length), (cx, cy - length)
            pts = [end, (cx - head, cy - length + head), (cx + head, cy - length + head)]
        elif action == 1:  # Down
            start, end = (cx, cy - length), (cx, cy + length)
            pts = [end, (cx - head, cy + length - head), (cx + head, cy + length - head)]
        elif action == 2:  # Left
            start, end = (cx + length, cy), (cx - length, cy)
            pts = [end, (cx - length + head, cy - head), (cx - length + head, cy + head)]
        else:  # Right
            start, end = (cx - length, cy), (cx + length, cy)
            pts = [end, (cx + length - head, cy - head), (cx + length - head, cy + head)]

        pygame.draw.line(self.screen, color, start, end, 2)
        pygame.draw.polygon(self.screen, color, pts)

    def draw_four_way_arrows(self, cx, cy):
        offset = 10
        self.draw_arrow(cx, cy - offset, 0, length=5, head=3, color=(120, 130, 145))
        self.draw_arrow(cx, cy + offset, 1, length=5, head=3, color=(120, 130, 145))
        self.draw_arrow(cx - offset, cy, 2, length=5, head=3, color=(120, 130, 145))
        self.draw_arrow(cx + offset, cy, 3, length=5, head=3, color=(120, 130, 145))

    def draw(self):
        self.screen.fill(BG_COLOR)
        is_planning = self.mode in ["Value Iteration", "Policy Iteration"]

        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                rect = pygame.Rect(c * CELL_SIZE, r * CELL_SIZE, CELL_SIZE, CELL_SIZE)
                cx = c * CELL_SIZE + CELL_SIZE // 2
                cy = r * CELL_SIZE + CELL_SIZE // 2
                pos = (r, c)
                s = self.env.pos_to_state(pos)

                if pos == self.env.start_pos:
                    pygame.draw.rect(self.screen, START_COLOR, rect)
                    val_str = f"{self.V[s]:.1f}" if (is_planning and self.show_values) else ""
                    lbl = self.font_cell.render("START", True, TEXT_WHITE)
                    self.screen.blit(lbl, lbl.get_rect(center=(cx, cy - 12 if val_str else cy)))
                    if val_str:
                        vl = self.font_val.render(val_str, True, TEXT_WHITE)
                        self.screen.blit(vl, vl.get_rect(center=(cx, cy + 12)))

                elif pos == self.env.goal_pos:
                    pygame.draw.rect(self.screen, GOAL_COLOR, rect)
                    lbl = self.font_cell.render("GOAL", True, TEXT_WHITE)
                    self.screen.blit(lbl, lbl.get_rect(center=(cx, cy - 10)))
                    lbl2 = self.font_val.render("+100", True, TEXT_WHITE)
                    self.screen.blit(lbl2, lbl2.get_rect(center=(cx, cy + 12)))

                elif pos in self.env.obstacles:
                    pygame.draw.rect(self.screen, OBSTACLE_COLOR, rect)
                    lbl = self.font_cell.render("X", True, TEXT_WHITE)
                    self.screen.blit(lbl, lbl.get_rect(center=rect.center))

                else:
                    if is_planning and self.plan_iter > 0:
                        cell_bg = value_to_heat_color(self.V[s])
                        txt_col = TEXT_WHITE if self.V[s] > 55 else TEXT_DARK
                    else:
                        cell_bg = BG_COLOR
                        txt_col = TEXT_DARK
                    pygame.draw.rect(self.screen, cell_bg, rect)

                    if self.show_values:
                        val = self.V[s] if is_planning else (np.max(self.Q[s]) if np.any(self.Q[s] != 0) else 0.0)
                        if is_planning or np.any(self.Q[s] != 0):
                            v_surf = self.font_val.render(f"{val:.1f}", True, txt_col)
                            self.screen.blit(v_surf, v_surf.get_rect(center=(cx, cy - 22)))

                    if self.show_arrows:
                        arrow_y = cy + 12 if self.show_values else cy
                        if self.mode == "Policy Iteration" and self.plan_iter == 0:
                            self.draw_four_way_arrows(cx, arrow_y)
                        elif is_planning and self.plan_iter > 0:
                            arr_col = (255, 220, 100) if self.V[s] > 55 else ARROW_COLOR
                            self.draw_arrow(cx, arrow_y, self.policy[s], color=arr_col)
                        elif not is_planning and np.any(self.Q[s] != 0):
                            self.draw_arrow(cx, arrow_y, int(np.argmax(self.Q[s])))

                pygame.draw.rect(self.screen, GRID_LINE, rect, 1)

        if not (is_planning and self.planning_phase):
            if len(self.trail) > 1:
                points = [(c * CELL_SIZE + CELL_SIZE // 2, r * CELL_SIZE + CELL_SIZE // 2) for r, c in self.trail]
                pygame.draw.lines(self.screen, TRAIL_COLOR, False, points, 4)

            rr, rc = self.env.state_to_pos(self.state)
            center = (rc * CELL_SIZE + CELL_SIZE // 2, rr * CELL_SIZE + CELL_SIZE // 2)
            if self.collision_flash > 0:
                pygame.draw.circle(self.screen, (255, 50, 50), center, 30, 4)
                self.collision_flash -= 1
            pygame.draw.circle(self.screen, ROBOT_COLOR, center, 21)
            pygame.draw.circle(self.screen, TEXT_WHITE, center, 21, 2)
            r_lbl = self.font_small.render("BOT", True, TEXT_WHITE)
            self.screen.blit(r_lbl, r_lbl.get_rect(center=center))

        panel_rect = pygame.Rect(GRID_PX, 0, PANEL_WIDTH, HEIGHT)
        pygame.draw.rect(self.screen, PANEL_BG, panel_rect)

        x = GRID_PX + 18
        y = 16

        def put_text(txt, font, color, dy=23):
            nonlocal y
            surf = font.render(txt, True, color)
            self.screen.blit(surf, (x, y))
            y += dy
            
        diff_name = MAZE_NAMES[self.maze_idx]
        diff_colors = {
            "Easy": (76, 175, 80),
            "Medium": (255, 193, 7),
            "Hard": (239, 83, 80),
        }
        put_text(f"Difficulty: {diff_name}", self.font_text, diff_colors[diff_name], 23)
        put_text("AI630 Robot Simulator", self.font_title, ACCENT_COLOR, 30)
        put_text(f"Mode: {self.mode}", self.font_text, TEXT_WHITE, 23)
        put_text(f"Maze: {self.current_maze_label}", self.font_text, TEXT_WHITE, 23)
        put_text(f"Dynamics: {'Stochastic (20%)' if self.is_stochastic else 'Deterministic'}", self.font_text, TEXT_WHITE, 23)
        put_text(f"Max Iterations: {self.max_iterations}", self.font_text, TRAIL_COLOR, 23)
        put_text(f"Speed: {SPEED_LEVELS[self.speed_idx]} FPS {'[PAUSED]' if self.paused else ''}", self.font_text, TRAIL_COLOR, 30)

        pygame.draw.line(self.screen, (70, 78, 90), (x, y - 8), (WIDTH - 18, y - 8), 1)

        put_text("Live Metrics", self.font_title, ACCENT_COLOR, 26)
        if is_planning:
            status = "Converged!" if self.plan_converged else ("Max Iters Reached" if not self.planning_phase else "Planning Live...")
            status_col = START_COLOR if not self.planning_phase else TRAIL_COLOR
            put_text(f"Status: {status}", self.font_text, status_col, 23)
            put_text(f"Iteration: {self.plan_iter} / {self.max_iterations}", self.font_text, TEXT_WHITE, 23)
            put_text(f"Start V(0): {self.V[0]:.2f}", self.font_text, TEXT_WHITE, 23)
            if self.mode == "Value Iteration":
                put_text(f"Delta: {self.plan_delta:.6f}", self.font_text, TEXT_MUTED, 23)
            else:
                init_note = "Init: 25% All Dirs" if self.plan_iter == 0 else "Policy Improved"
                put_text(f"Policy: {init_note}", self.font_text, TEXT_MUTED, 23)
            put_text(f"Path Steps: {self.ep_steps} | Last: {self.last_steps}", self.font_text, START_COLOR, 28)
        else:
            put_text(f"Episode: {self.episode}", self.font_text, TEXT_WHITE, 23)
            put_text(f"Epsilon: {self.epsilon:.3f}", self.font_text, TEXT_WHITE, 23)
            put_text(f"Steps: {self.ep_steps} | Reward: {self.ep_reward:.0f}", self.font_text, TEXT_WHITE, 23)
            put_text(f"Last Reward: {self.last_reward:.0f}", self.font_text, START_COLOR, 23)
            put_text(f"Last Steps: {self.last_steps}", self.font_text, START_COLOR, 28)

        pygame.draw.line(self.screen, (70, 78, 90), (x, y - 8), (WIDTH - 18, y - 8), 1)

        put_text("Controls", self.font_title, ACCENT_COLOR, 25)
        controls = [
            "[1] Q-Learning   [2] SARSA",
            "[3] Value Iter.  [4] Policy Iter.",
            "[M] Maze: Easy -> Medium -> Hard",
            "[G] Generate Random Obstacles",
            "[+ / -] Change Max Iterations",
            "[N] Step 1 Iter/Move (when paused)",
            "[F] Fast-Forward (+50 Eps / Finish)",
            "[S] Deterministic / Stochastic",
            "[V] Toggle V(s)   [A] Toggle Arrows",
            "[UP/DN] Speed     [SPACE] Pause",
            "[R] Reset Current Mode",
        ]
        for line in controls:
            put_text(line, self.font_small, TEXT_MUTED, 19)

        pygame.display.flip()

    def run(self):
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_1:
                        self.mode = "Q-Learning"
                        self.build_env_and_reset()
                    elif event.key == pygame.K_2:
                        self.mode = "SARSA"
                        self.build_env_and_reset()
                    elif event.key == pygame.K_3:
                        self.mode = "Value Iteration"
                        self.build_env_and_reset()
                    elif event.key == pygame.K_4:
                        self.mode = "Policy Iteration"
                        self.build_env_and_reset()
                    elif event.key == pygame.K_m:
                        self.custom_random_obs = None
                        self.maze_idx = (self.maze_idx + 1) % len(MAZE_NAMES)
                        self.build_env_and_reset()
                    elif event.key == pygame.K_g:
                        n_obs = len(MAZE_LEVELS[MAZE_NAMES[self.maze_idx]])
                        self.custom_random_obs = generate_random_obstacles(size=GRID_SIZE, num_obstacles=n_obs)
                        self.build_env_and_reset()
                    elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS, pygame.K_RIGHTBRACKET):
                        self.max_iter_idx = min(len(MAX_ITER_OPTIONS) - 1, self.max_iter_idx + 1)
                        self.build_env_and_reset()
                    elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS, pygame.K_LEFTBRACKET):
                        self.max_iter_idx = max(0, self.max_iter_idx - 1)
                        self.build_env_and_reset()
                    elif event.key == pygame.K_n:
                        if self.mode in ["Value Iteration", "Policy Iteration"] and self.planning_phase:
                            self.step_planning_once()
                        else:
                            self.step_once()
                    elif event.key == pygame.K_SPACE:
                        self.paused = not self.paused
                    elif event.key == pygame.K_UP:
                        self.speed_idx = min(len(SPEED_LEVELS) - 1, self.speed_idx + 1)
                    elif event.key == pygame.K_DOWN:
                        self.speed_idx = max(0, self.speed_idx - 1)
                    elif event.key == pygame.K_f:
                        self.fast_forward()
                    elif event.key == pygame.K_s:
                        self.is_stochastic = not self.is_stochastic
                        self.build_env_and_reset()
                    elif event.key == pygame.K_a:
                        self.show_arrows = not self.show_arrows
                    elif event.key == pygame.K_v:
                        self.show_values = not self.show_values
                    elif event.key == pygame.K_r:
                        self.build_env_and_reset()

            if not self.paused:
                self.step_once()

            self.draw()
            self.clock.tick(SPEED_LEVELS[self.speed_idx])

        pygame.quit()
        sys.exit()


if __name__ == "__main__":
    sim = InteractiveSimulator()
    sim.run()