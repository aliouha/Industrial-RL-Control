from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from src.environment.tank_system import TankSystemEnv
import os

# --- Configuration ---
# On crée l'environnement
env = TankSystemEnv()

# On utilise une "vectorisation" (même si c'est juste 1 env, c'est une bonne pratique)
env = make_vec_env(lambda: env, n_envs=1)

# --- Choix de l'algorithme : PPO ---
# C'est un algorithme de pointe, stable et efficace.
# "MlpPolicy" signifie que le cerveau de l'IA est un réseau de neurones simple (Multilayer Perceptron).
model = PPO("MlpPolicy", env, verbose=1)

# --- Entraînement ---
print("Début de l'entraînement de l'IA (50 000 étapes)...")
# 50 000 étapes est suffisant pour ce système simple
model.learn(total_timesteps=50000)

# --- Sauvegarde ---
# On sauvegarde le "cerveau" de l'IA
save_path = "results/rl_tank_model"
model.save(save_path)

print(f"Entraînement terminé ! Modèle sauvegardé sous : {save_path}.zip")