import random
from collections import deque

EASY_OBSTACLES = [
    (1, 2), (1, 3), (2, 2),
    (3, 5), (4, 5), (5, 5),
    (5, 1), (5, 2), (6, 2),
    (2, 6), (6, 4)
]

MEDIUM_OBSTACLES = [
    (0, 4),
    (1, 2), (1, 3),
    (2, 2), (2, 6),
    (3, 1), (3, 5),
    (4, 5),
    (5, 1), (5, 2), (5, 5),
    (6, 2), (6, 4), (6, 6)
]

HARD_OBSTACLES = [
    (0, 2), (1, 2), (2, 2), (3, 2), (4, 2),
    (3, 5), (4, 5), (5, 5), (6, 5), (7, 5),
    (1, 1), (3, 1), (7, 0), (7, 1),
    (6, 4), (0, 4), (0, 7), (4, 7)
]

MAZE_LEVELS = {
    "Easy": EASY_OBSTACLES,
    "Medium": MEDIUM_OBSTACLES,
    "Hard": HARD_OBSTACLES
}


def has_valid_path(size, start_pos, goal_pos, obstacles):
    obs_set = set(obstacles)
    queue = deque([start_pos])
    visited = {start_pos}
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while queue:
        r, c = queue.popleft()
        if (r, c) == goal_pos:
            return True
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if (0 <= nr < size and 0 <= nc < size and
                    (nr, nc) not in obs_set and (nr, nc) not in visited):
                visited.add((nr, nc))
                queue.append((nr, nc))
    return False


def generate_random_obstacles(size=8, num_obstacles=14, start_pos=(0, 0), goal_pos=(7, 7)):
    all_cells = [
        (r, c) for r in range(size) for c in range(size)
        if (r, c) != start_pos and (r, c) != goal_pos
    ]

    for _ in range(500):
        obstacles = random.sample(all_cells, num_obstacles)
        if has_valid_path(size, start_pos, goal_pos, obstacles):
            return obstacles

    return MEDIUM_OBSTACLES


if __name__ == "__main__":
    for name, obs in MAZE_LEVELS.items():
        valid = has_valid_path(8, (0, 0), (7, 7), obs)
        print(f"{name:<8} | Obstacles: {len(obs):<2} | Valid Path: {valid}")
    rand_obs = generate_random_obstacles(num_obstacles=15)
    print(f"Random   | Obstacles: {len(rand_obs):<2} | Valid Path: {has_valid_path(8, (0, 0), (7, 7), rand_obs)}")