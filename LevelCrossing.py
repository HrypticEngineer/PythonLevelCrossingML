import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

L = 32
road_row = L // 2
train_col = L // 2
v_max = 4
p_slow = 0.3
T = 100
num_cars = 8
train_length = 4
num_episodes = 500
gamma = 0.95
display_every = 5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.net(x)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x)

actor = Actor().to(device)
critic = Critic().to(device)

actor_optimizer = optim.Adam(actor.parameters(), lr=0.001)
critic_optimizer = optim.Adam(critic.parameters(), lr=0.001)

# ---------------- STATE FUNCTION ----------------
def get_state(train_head, waiting_cars, light):
    train_center = (train_head - train_length // 2) % L
    dist = abs(train_center - road_row)
    dist_norm = dist / L
    wait_norm = waiting_cars / num_cars
    light_norm = light
    return np.array([dist_norm, wait_norm, light_norm], dtype=np.float32)

# ---------------- ACTION SELECTION ----------------
def select_action(state):
    state_tensor = torch.tensor(state, dtype=torch.float32).to(device)
    probs = actor(state_tensor)
    dist = torch.distributions.Categorical(probs)
    action = dist.sample()
    return action.item(), dist.log_prob(action), probs

# ---------------- PLOTTING SETUP ----------------
plt.ion()
fig, (ax_sim, ax_curve) = plt.subplots(1, 2, figsize=(12,6))
episode_rewards = []

# ================= TRAINING LOOP =================
for episode in range(num_episodes):

    grid = np.zeros((L,L), dtype=int)
    car_ids = np.arange(1, num_cars+1)
    car_positions = np.random.choice(L, num_cars, replace=False)

    for car_id, c in zip(car_ids, car_positions):
        grid[road_row, c] = car_id

    train_head = 0
    light = 0
    total_reward = 0

    for t in range(T):

        new_grid = np.zeros_like(grid)
        waiting_cars = np.sum(grid[road_row] > 0)

        state = get_state(train_head, waiting_cars, light)
        action, log_prob, probs = select_action(state)
        light = action
        green_light = bool(light)

        # ----- Move Train -----
        train_head = (train_head + 1) % L
        for i in range(train_length):
            train_cell = (train_head - i) % L
            new_grid[train_cell, train_col] = -1

        # ----- Move Cars -----
        cars_crossed = 0
        for c in range(L):
            car_id = grid[road_row, c]
            if car_id > 0:
                v = v_max
                gap = 1
                while gap <= v:
                    next_c = (c + gap) % L
                    if grid[road_row, next_c] > 0:
                        break
                    if next_c == train_col and not green_light:
                        break
                    gap += 1
                v = gap - 1
                if np.random.rand() < p_slow:
                    v = max(v-1, 0)
                new_c = (c + v) % L
                if c < train_col <= new_c:
                    cars_crossed += 1
                new_grid[road_row, new_c] = car_id

        reward = cars_crossed * 2 - 0.1 * waiting_cars + 1.0
        total_reward += reward

        next_waiting = np.sum(new_grid[road_row] > 0)
        next_state = get_state(train_head, next_waiting, light)

        # ----- Actor-Critic Update -----
        state_tensor = torch.tensor(state, dtype=torch.float32).to(device)
        next_state_tensor = torch.tensor(next_state, dtype=torch.float32).to(device)
        reward_tensor = torch.tensor(reward, dtype=torch.float32).to(device)

        value = critic(state_tensor)
        next_value = critic(next_state_tensor).detach()

        td_target = reward_tensor + gamma * next_value
        advantage = td_target - value

        # Actor loss
        entropy = -torch.sum(probs * torch.log(probs + 1e-8))
        actor_loss = -log_prob * advantage.detach() - 0.01 * entropy

        # Critic loss
        critic_loss = advantage.pow(2)

        actor_optimizer.zero_grad()
        critic_optimizer.zero_grad()

        actor_loss.backward()
        critic_loss.backward()

        actor_optimizer.step()
        critic_optimizer.step()

        grid = new_grid.copy()

        # ----- DISPLAY -----
        if t % display_every == 0 or t == T-1:
            ax_sim.clear()
            ax_sim.imshow(grid, cmap='tab20', vmin=-1, vmax=num_cars)
            ax_sim.set_title(f"Episode {episode+1} Step {t} | Light: {'Green' if green_light else 'Red'}")
            ax_sim.set_xticks([])
            ax_sim.set_yticks([])

            ax_curve.clear()
            ax_curve.plot(episode_rewards + [total_reward])
            ax_curve.set_title("Learning Curve")
            ax_curve.set_xlabel("Episode")
            ax_curve.set_ylabel("Total Reward")
            ax_curve.grid(True)

            plt.pause(0.001)

    episode_rewards.append(total_reward)

    if (episode+1) % 50 == 0:
        print(f"Episode {episode+1} Reward: {total_reward:.2f}")

plt.ioff()
plt.show()

# Save trained actor
torch.save(actor.state_dict(), "trained_traffic_actor.pth")