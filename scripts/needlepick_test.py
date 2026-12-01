import gym
import surrol.gym

print("Creating NeedlePick environment...")
env = gym.make("NeedlePick-v0")

try:
    print("Environment created successfully.")

    obs = env.reset()
    print("Environment reset successfully.")
    print("Observation type:", type(obs))
    print("Observation space:", env.observation_space)
    print("Action space:", env.action_space)

    action = env.action_space.sample()
    result = env.step(action)

    print("One simulation step completed.")
    print("Number of values returned by step():", len(result))

finally:
    env.close()
    print("Environment closed.")
