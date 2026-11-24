"""
env/pong_env.py
================
A complete, plug-and-play Pong environment with a clean Gym-style API.

You do NOT need to touch this file or learn Pygame to complete the course.
Just import PongEnv and use reset() / step() / get_state() like any other
Gym-style RL environment.

-------------------------------------------------------------------------
CONVENTION
-------------------------------------------------------------------------
- The AGENT always controls the RIGHT paddle.
- The OPPONENT (left paddle) is controlled by `opponent_policy`:
      "bot"    -> simple rule-based tracking bot (built in, difficulty-tunable)
      "human"  -> keyboard control for a human, using W (up) / S (down).
                  Requires render=True.
      "static" -> opponent paddle never moves (useful for debugging only).
- An episode = one "point" / rally. `done=True` fires the instant a point
  is scored. Call reset() again to start the next point.
- Reward is always from the AGENT's (right paddle's) point of view:
      +1.0  agent scores (opponent missed the ball)
      -1.0  agent concedes (agent missed the ball)
       0.0  every other step

-------------------------------------------------------------------------
STATE VECTOR (5 features, normalized to roughly [-1, 1])
-------------------------------------------------------------------------
    [ball_x, ball_y, ball_vx, ball_vy, paddle_y]
"""

import sys
import random

import numpy as np
import pygame

# ---------------------------------------------------------------------
# Config constants
# ---------------------------------------------------------------------
WIDTH, HEIGHT = 800, 400
PADDLE_WIDTH, PADDLE_HEIGHT = 10, 80
BALL_SIZE = 10
PADDLE_SPEED = 6
BALL_SPEED_INIT = 5
MAX_BALL_SPEED = 12
FPS = 60

LEFT_X = 20
RIGHT_X = WIDTH - 20 - PADDLE_WIDTH

ACTION_STAY, ACTION_UP, ACTION_DOWN = 0, 1, 2
ACTIONS = (ACTION_STAY, ACTION_UP, ACTION_DOWN)


class PongEnv:
    """Gym-style Pong environment. See module docstring for full contract."""

    def __init__(self, render=False, opponent_policy="bot", bot_difficulty=0.9, seed=None):
        """
        Args:
            render:          if True, opens a Pygame window and draws every step.
            opponent_policy: "bot" | "human" | "static" (see module docstring).
            bot_difficulty:  float in [0, 1]. 1.0 = bot tracks the ball perfectly.
                             Lower values make the bot sloppier (bigger dead zone).
            seed:            optional int for reproducible ball launch angles.
        """
        self.render_enabled = render
        self.opponent_policy = opponent_policy
        self.bot_difficulty = bot_difficulty

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self.screen = None
        self.clock = None
        self.font = None
        if self.render_enabled:
            pygame.init()
            self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
            pygame.display.set_caption("Pong RL Env")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("consolas", 20)

        self.left_score = 0
        self.right_score = 0

        # populated by reset()
        self.left_y = self.right_y = 0.0
        self.ball_x = self.ball_y = 0.0
        self.ball_vx = self.ball_vy = 0.0
        self.done = False
        self.steps = 0

        self.reset()

    # ------------------------------------------------------------------
    def reset(self):
        """Resets ball + paddles for a new point. Returns the agent's state vector."""
        self.left_y = HEIGHT / 2 - PADDLE_HEIGHT / 2
        self.right_y = HEIGHT / 2 - PADDLE_HEIGHT / 2

        self.ball_x = WIDTH / 2
        self.ball_y = HEIGHT / 2

        direction = random.choice([-1, 1])
        angle = random.uniform(-0.4, 0.4)  # radians; limits how steep the launch is
        self.ball_vx = direction * BALL_SPEED_INIT * float(np.cos(angle))
        self.ball_vy = BALL_SPEED_INIT * float(np.sin(angle))

        self.done = False
        self.steps = 0
        return self.get_state()

    # ------------------------------------------------------------------
    def get_state(self, side="right"):
        """
        Returns the normalized 5-feature state vector:
            [ball_x, ball_y, ball_vx, ball_vy, paddle_y]

        side="right" (default) -> the agent's point of view (right paddle).
        side="left"             -> MIRRORED point of view, as if the LEFT
                                    paddle were the agent (ball_x and ball_vx
                                    are flipped in sign). This lets the same
                                    network later control either paddle for
                                    self-play (Phase 2), with no retraining
                                    needed to "see" the game from both sides.
        """
        bx = (self.ball_x / WIDTH) * 2 - 1
        by = (self.ball_y / HEIGHT) * 2 - 1
        bvx = float(np.clip(self.ball_vx / MAX_BALL_SPEED, -1, 1))
        bvy = float(np.clip(self.ball_vy / MAX_BALL_SPEED, -1, 1))

        if side == "right":
            paddle_center = self.right_y + PADDLE_HEIGHT / 2
            py = (paddle_center / HEIGHT) * 2 - 1
            state = np.array([bx, by, bvx, bvy, py], dtype=np.float32)
        elif side == "left":
            paddle_center = self.left_y + PADDLE_HEIGHT / 2
            py = (paddle_center / HEIGHT) * 2 - 1
            state = np.array([-bx, by, -bvx, bvy, py], dtype=np.float32)
        else:
            raise ValueError(f"side must be 'right' or 'left', got {side!r}")
        return state

    # ------------------------------------------------------------------
    def step(self, action):
        """
        Advances the environment by exactly one frame.

        Args:
            action: int in {0, 1, 2} = {STAY, UP, DOWN} for the AGENT (right paddle).

        Returns:
            next_state : np.ndarray, shape (5,)  -- see get_state()
            reward     : float                   -- from the agent's perspective
            done       : bool                    -- True exactly on the frame a point is scored
            info       : dict with keys 'left_score', 'right_score', 'who_scored'
        """
        if action not in ACTIONS:
            raise ValueError(f"action must be one of {ACTIONS}, got {action}")

        self._move_paddle(action, side="right")

        opp_action = self._opponent_action()
        self._move_paddle(opp_action, side="left")

        self._move_ball()
        reward, done, info = self._handle_collisions_and_scoring()

        self.steps += 1
        if self.render_enabled:
            self.render()

        return self.get_state(), reward, done, info

    # ------------------------------------------------------------------
    def _move_paddle(self, action, side):
        if action == ACTION_UP:
            delta = -PADDLE_SPEED
        elif action == ACTION_DOWN:
            delta = PADDLE_SPEED
        else:
            delta = 0

        if side == "right":
            self.right_y = float(np.clip(self.right_y + delta, 0, HEIGHT - PADDLE_HEIGHT))
        else:
            self.left_y = float(np.clip(self.left_y + delta, 0, HEIGHT - PADDLE_HEIGHT))

    # ------------------------------------------------------------------
    def _opponent_action(self):
        """Built-in rule-based bot, OR human keyboard input (W/S) for the LEFT paddle."""
        if self.opponent_policy == "static":
            return ACTION_STAY

        if self.opponent_policy == "human":
            keys = pygame.key.get_pressed()
            if keys[pygame.K_w]:
                return ACTION_UP
            if keys[pygame.K_s]:
                return ACTION_DOWN
            return ACTION_STAY

        # default: simple rule-based tracking bot
        paddle_center = self.left_y + PADDLE_HEIGHT / 2
        error = self.ball_y - paddle_center

        # bot_difficulty controls tracking precision (1.0 = perfect, lower = sloppier)
        dead_zone = (1.0 - self.bot_difficulty) * PADDLE_HEIGHT * 0.5
        if error > dead_zone:
            return ACTION_DOWN
        elif error < -dead_zone:
            return ACTION_UP
        return ACTION_STAY

    # ------------------------------------------------------------------
    def _move_ball(self):
        self.ball_x += self.ball_vx
        self.ball_y += self.ball_vy

        if self.ball_y <= 0:
            self.ball_y = 0
            self.ball_vy *= -1
        elif self.ball_y >= HEIGHT - BALL_SIZE:
            self.ball_y = HEIGHT - BALL_SIZE
            self.ball_vy *= -1

    # ------------------------------------------------------------------
    def _handle_collisions_and_scoring(self):
        reward, done = 0.0, False
        info = {"left_score": self.left_score, "right_score": self.right_score, "who_scored": None}

        # Left paddle collision
        if (self.ball_x <= LEFT_X + PADDLE_WIDTH and
                self.left_y <= self.ball_y <= self.left_y + PADDLE_HEIGHT and
                self.ball_vx < 0):
            self.ball_x = LEFT_X + PADDLE_WIDTH
            self._bounce(side="left")

        # Right paddle collision
        if (self.ball_x + BALL_SIZE >= RIGHT_X and
                self.right_y <= self.ball_y <= self.right_y + PADDLE_HEIGHT and
                self.ball_vx > 0):
            self.ball_x = RIGHT_X - BALL_SIZE
            self._bounce(side="right")

        # Scoring (ball off left or right edge)
        if self.ball_x < 0:
            self.right_score += 1
            reward, done, info["who_scored"] = 1.0, True, "right"
        elif self.ball_x > WIDTH:
            self.left_score += 1
            reward, done, info["who_scored"] = -1.0, True, "left"

        info["left_score"], info["right_score"] = self.left_score, self.right_score
        return reward, done, info

    def _bounce(self, side):
        self.ball_vx *= -1
        # add "english" based on where it hit the paddle, and a small speed-up
        paddle_y = self.left_y if side == "left" else self.right_y
        relative_hit = ((self.ball_y - paddle_y) / PADDLE_HEIGHT) - 0.5  # in [-0.5, 0.5]
        self.ball_vy += relative_hit * 4

        speed = float(np.sqrt(self.ball_vx ** 2 + self.ball_vy ** 2))
        if speed > 0:
            scale = min(MAX_BALL_SPEED / speed, 1.05)  # cap speed, slight ramp-up over rally
            self.ball_vx *= scale
            self.ball_vy *= scale

    # ------------------------------------------------------------------
    def render(self):
        """Draws the current frame. No-op if render=False."""
        if not self.render_enabled:
            return

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        self.screen.fill((15, 15, 15))
        pygame.draw.rect(self.screen, (255, 255, 255), (LEFT_X, self.left_y, PADDLE_WIDTH, PADDLE_HEIGHT))
        pygame.draw.rect(self.screen, (255, 255, 255), (RIGHT_X, self.right_y, PADDLE_WIDTH, PADDLE_HEIGHT))
        pygame.draw.ellipse(self.screen, (255, 255, 255), (self.ball_x, self.ball_y, BALL_SIZE, BALL_SIZE))
        pygame.draw.aaline(self.screen, (80, 80, 80), (WIDTH // 2, 0), (WIDTH // 2, HEIGHT))

        score_text = self.font.render(f"{self.left_score}   {self.right_score}", True, (255, 255, 255))
        self.screen.blit(score_text, (WIDTH // 2 - 20, 10))

        pygame.display.flip()
        self.clock.tick(FPS)

    def close(self):
        if self.render_enabled:
            pygame.quit()


# =========================================================================
# Manual smoke test: run this file directly to sanity-check the env.
# YOU control the RIGHT paddle with the UP / DOWN arrow keys.
# The LEFT paddle is the built-in rule-based bot.
# =========================================================================
if __name__ == "__main__":
    env = PongEnv(render=True, opponent_policy="bot", bot_difficulty=0.85)
    state = env.reset()
    print("Initial state [ball_x, ball_y, ball_vx, ball_vy, paddle_y]:", state)

    running = True
    while running:
        keys = pygame.key.get_pressed()
        if keys[pygame.K_UP]:
            action = ACTION_UP
        elif keys[pygame.K_DOWN]:
            action = ACTION_DOWN
        else:
            action = ACTION_STAY

        state, reward, done, info = env.step(action)

        if done:
            print(f"Point scored by {info['who_scored']:>5}  |  "
                  f"Score  left={info['left_score']}  right={info['right_score']}")
            state = env.reset()

""" Data science bootcamp udemy,Udemy numpy,udemy pandas,linear algebra,e-book reading,bank loan follow up process,interior dsign for new house,book reading,DSA with copilot,coursera
"""