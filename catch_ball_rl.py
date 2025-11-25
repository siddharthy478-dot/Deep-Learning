import numpy as np
import pygame
import sys
import time

# Environment Configuration
GRID_SIZE = 10  # 10x10 grid
PADDLE_WIDTH = 2
CELL_SIZE = 50
WINDOW_SIZE = GRID_SIZE * CELL_SIZE

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
BLUE = (0, 100, 255)
RED = (255, 0, 0)
GREEN = (0, 255, 0)

class CatchBallEnv:
    """Simple Catch the Ball Environment"""
    
    def __init__(self):
        self.grid_size = GRID_SIZE
        self.paddle_width = PADDLE_WIDTH
        self.reset()
    
    def reset(self):
        """Reset environment to initial state"""
        self.paddle_pos = self.grid_size // 2  # Paddle center position
        self.ball_x = np.random.randint(0, self.grid_size)
        self.ball_y = 0
        self.done = False
        return self.get_state()
    
    def get_state(self):
        """Return current state as tuple"""
        return (self.paddle_pos, self.ball_x, self.ball_y)
    
    def step(self, action):
        """
        Take action and return next state, reward, done
        Actions: 0=Left, 1=Stay, 2=Right
        """
        # Move paddle based on action
        if action == 0 and self.paddle_pos > 0:  # Move Left
            self.paddle_pos -= 1
        elif action == 2 and self.paddle_pos < self.grid_size - self.paddle_width:  # Move Right
            self.paddle_pos += 1
        # action == 1: Stay (no movement)
        
        # Move ball down
        self.ball_y += 1
        
        # Check if ball reached bottom
        reward = 0
        if self.ball_y >= self.grid_size:
            self.done = True
            # Check if ball is caught
            if self.paddle_pos <= self.ball_x < self.paddle_pos + self.paddle_width:
                reward = 1  # Caught the ball
            else:
                reward = -1  # Missed the ball
        
        return self.get_state(), reward, self.done
    
    def get_num_states(self):
        """Return total number of possible states"""
        return self.grid_size * self.grid_size * self.grid_size
    
    def get_num_actions(self):
        """Return number of actions"""
        return 3


class QLearningAgent:
    """Q-Learning Agent"""
    
    def __init__(self, num_states, num_actions, learning_rate=0.1, 
                 discount_factor=0.95, epsilon=1.0, epsilon_decay=0.995, 
                 epsilon_min=0.01):
        self.num_actions = num_actions
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Q-table: dictionary for sparse representation
        self.q_table = {}
    
    def get_q_value(self, state, action):
        """Get Q-value for state-action pair"""
        return self.q_table.get((state, action), 0.0)
    
    def choose_action(self, state, training=True):
        """Choose action using epsilon-greedy policy"""
        if training and np.random.random() < self.epsilon:
            return np.random.randint(0, self.num_actions)
        else:
            # Choose best action
            q_values = [self.get_q_value(state, a) for a in range(self.num_actions)]
            return np.argmax(q_values)
    
    def update(self, state, action, reward, next_state, done):
        """Update Q-table using Q-learning update rule"""
        current_q = self.get_q_value(state, action)
        
        if done:
            target_q = reward
        else:
            max_next_q = max([self.get_q_value(next_state, a) 
                             for a in range(self.num_actions)])
            target_q = reward + self.gamma * max_next_q
        
        # Q-learning update
        new_q = current_q + self.lr * (target_q - current_q)
        self.q_table[(state, action)] = new_q
    
    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train_agent(episodes=500, render_every=100):
    """Train the Q-learning agent"""
    env = CatchBallEnv()
    agent = QLearningAgent(
        num_states=env.get_num_states(),
        num_actions=env.get_num_actions()
    )
    
    scores = []
    catches = []
    
    print("Starting Training...")
    print("-" * 50)
    
    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        
        while not env.done:
            action = agent.choose_action(state, training=True)
            next_state, reward, done = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
        
        scores.append(total_reward)
        catches.append(1 if total_reward > 0 else 0)
        agent.decay_epsilon()
        
        # Print progress
        if (episode + 1) % 50 == 0:
            avg_score = np.mean(scores[-50:])
            catch_rate = np.mean(catches[-50:]) * 100
            print(f"Episode {episode + 1}/{episodes} | "
                  f"Avg Score: {avg_score:.2f} | "
                  f"Catch Rate: {catch_rate:.1f}% | "
                  f"Epsilon: {agent.epsilon:.3f}")
    
    print("-" * 50)
    print("Training Complete!")
    print(f"Final Catch Rate (last 100): {np.mean(catches[-100:]) * 100:.1f}%")
    
    return agent, env


def visualize_agent(agent, env, num_episodes=10):
    """Visualize trained agent using Pygame"""
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
    pygame.display.set_caption("Catch the Ball - RL Agent")
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 36)
    
    episode = 0
    total_catches = 0
    
    while episode < num_episodes:
        state = env.reset()
        episode += 1
        
        while not env.done:
            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return
            
            # Agent chooses action
            action = agent.choose_action(state, training=False)
            next_state, reward, done = env.step(action)
            
            # Draw
            screen.fill(WHITE)
            
            # Draw grid lines
            for i in range(GRID_SIZE + 1):
                pygame.draw.line(screen, (200, 200, 200), 
                               (i * CELL_SIZE, 0), 
                               (i * CELL_SIZE, WINDOW_SIZE))
                pygame.draw.line(screen, (200, 200, 200), 
                               (0, i * CELL_SIZE), 
                               (WINDOW_SIZE, i * CELL_SIZE))
            
            # Draw ball
            ball_rect = pygame.Rect(
                env.ball_x * CELL_SIZE + 5,
                env.ball_y * CELL_SIZE + 5,
                CELL_SIZE - 10,
                CELL_SIZE - 10
            )
            pygame.draw.circle(screen, RED, ball_rect.center, CELL_SIZE // 2 - 5)
            
            # Draw paddle
            paddle_rect = pygame.Rect(
                env.paddle_pos * CELL_SIZE,
                (GRID_SIZE - 1) * CELL_SIZE,
                PADDLE_WIDTH * CELL_SIZE,
                CELL_SIZE
            )
            pygame.draw.rect(screen, BLUE, paddle_rect)
            
            # Draw score
            score_text = font.render(
                f"Episode: {episode}/{num_episodes} | Catches: {total_catches}", 
                True, BLACK
            )
            screen.blit(score_text, (10, 10))
            
            pygame.display.flip()
            clock.tick(5)  # 5 FPS for visibility
            
            state = next_state
            
            if done:
                if reward > 0:
                    total_catches += 1
                    result_text = font.render("CAUGHT!", True, GREEN)
                else:
                    result_text = font.render("MISSED!", True, RED)
                
                screen.blit(result_text, (WINDOW_SIZE // 2 - 80, WINDOW_SIZE // 2))
                pygame.display.flip()
                time.sleep(1)
    
    # Show final results
    screen.fill(WHITE)
    final_text = font.render(
        f"Final Score: {total_catches}/{num_episodes}", 
        True, BLACK
    )
    screen.blit(final_text, (WINDOW_SIZE // 2 - 150, WINDOW_SIZE // 2))
    pygame.display.flip()
    time.sleep(3)
    
    pygame.quit()


if __name__ == "__main__":
    print("=" * 50)
    print("CATCH THE BALL - REINFORCEMENT LEARNING")
    print("=" * 50)
    print()
    
    # Train the agent
    trained_agent, env = train_agent(episodes=500)
    
    print()
    print("=" * 50)
    print("Starting Visualization...")
    print("Close the window when done.")
    print("=" * 50)
    print()
    
    # Visualize the trained agent
    visualize_agent(trained_agent, env, num_episodes=10)
    
    print("\nProgram finished!")