# Catch the Ball - Reinforcement Learning

## Overview

This project demonstrates a simple **Reinforcement Learning (RL)** agent that learns to catch a falling ball using the **Q-Learning** algorithm.

The environment consists of a **10 × 10 grid** where:

- A ball falls from a random position at the top of the grid.
- A paddle is located at the bottom.
- The agent controls the paddle by moving:
  - **Left**
  - **Stay**
  - **Right**
- The objective is to position the paddle to catch the falling ball.

The project uses **NumPy** for the learning algorithm and **Pygame** for visualizing the trained agent.

---

## Features

- Simple custom reinforcement learning environment
- Q-Learning implementation from scratch
- Epsilon-greedy exploration strategy
- Pygame visualization
- Training progress statistics

---

## Requirements

Install the required libraries:

```bash
pip install numpy pygame
```

---

## How to Run

Run the Python file:

```bash
python catch_ball.py
```

The program will:

1. Train the Q-Learning agent.
2. Display training statistics.
3. Open a Pygame window to visualize the trained agent catching the ball.

---

# Q-Learning Algorithm

## What is Q-Learning?

Q-Learning is a **model-free reinforcement learning algorithm** that allows an agent to learn the best action to take in each state through trial and error.

Instead of being told the correct moves, the agent learns by receiving **rewards** or **penalties** after taking actions.

The goal is to maximize the total reward over time.

---

## How It Works

The agent repeatedly interacts with the environment by following these steps:

1. Observe the current state.
2. Choose an action.
3. Perform the action.
4. Receive a reward.
5. Update its knowledge (Q-table).
6. Repeat until the episode ends.

Over many training episodes, the agent gradually learns which actions lead to the highest rewards.

---

## State Representation

Each state consists of:

- Paddle position
- Ball X position
- Ball Y position

Represented as:

```
(paddle_position, ball_x, ball_y)
```

---

## Actions

The agent has three possible actions:

| Action | Description |
|---------|-------------|
| 0 | Move Left |
| 1 | Stay |
| 2 | Move Right |

---

## Rewards

| Situation | Reward |
|----------|--------|
| Catch the ball | +1 |
| Miss the ball | -1 |

The agent learns to maximize the number of successful catches.

---

## Q-Table

The Q-table stores the expected reward for every **state-action** pair.

```
Q(State, Action)
```

Initially, all Q-values are zero.

As training progresses, the values are updated based on the rewards received.

---

## Q-Learning Update Rule

The Q-value is updated using:

```
Q(s,a) = Q(s,a) + α [R + γ max(Q(s',a')) − Q(s,a)]
```

Where:

- **α (Learning Rate):** Controls how quickly the agent learns.
- **γ (Discount Factor):** Determines the importance of future rewards.
- **R:** Immediate reward.
- **max(Q(s',a')):** Best possible future reward.

This update helps the agent improve its decisions over time.

---

## Exploration vs Exploitation

The project uses an **epsilon-greedy strategy**.

- **Exploration:** Try random actions to discover better strategies.
- **Exploitation:** Choose the action with the highest learned Q-value.

The exploration rate (**epsilon**) gradually decreases during training, allowing the agent to explore early and rely more on learned behavior later.

---

## Training Process

For each episode:

1. Reset the environment.
2. Let the ball fall.
3. Move the paddle using the chosen action.
4. Receive a reward at the end.
5. Update the Q-table.
6. Reduce epsilon slightly.
7. Repeat for multiple episodes.

After sufficient training, the agent learns to consistently move toward the falling ball.

---

## Project Structure

```
project/
│
├── catch_ball.py      # Main program
├── README.md          # Project documentation
```

---

## Sample Output

```
Starting Training...

Episode 50/500
Average Score: 0.24
Catch Rate: 62%

Episode 100/500
Average Score: 0.56
Catch Rate: 78%

...

Training Complete!

Final Catch Rate: 95%
```

*(Results may vary due to random initialization.)*

---

## Learning Outcome

This project demonstrates the fundamentals of Reinforcement Learning by showing how an agent can:

- Learn through trial and error
- Improve decisions using rewards
- Balance exploration and exploitation
- Build an optimal policy using Q-Learning

It serves as a beginner-friendly introduction to reinforcement learning concepts and implementing Q-Learning from scratch in Python.

---

## Author

Developed as a simple educational project to demonstrate Reinforcement Learning using Q-Learning in Python.
