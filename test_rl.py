import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from src.environment.tank_system import TankSystemEnv

# Charger l'environnement et le modèle entraîné
env = TankSystemEnv()
model = PPO.load("results/rl_tank_model", env=env)

obs, _ = env.reset()
done = False

times = []
heights = []
setpoints = []
flows = []

print("Test de l'agent RL...")

while not done:
    # L'IA prédit l'action à faire
    # deterministic=True signifie qu'on prend sa meilleure décision (pas d'exploration)
    action, _states = model.predict(obs, deterministic=True)
    
    # On exécute l'action
    obs, reward, terminated, truncated, _ = env.step(action)
    done = terminated or truncated
    
    # Sauvegarde des données
    times.append(env.time)
    heights.append(obs[0] * env.max_height)
    setpoints.append(env.setpoint)
    flows.append(action[0])

# --- Graphique ---
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(times, heights, label='Niveau RL', linewidth=2, color='blue')
plt.plot(times, setpoints, 'r--', label='Consigne')
plt.title('Contrôle par Intelligence Artificielle (PPO)')
plt.xlabel('Temps (s)')
plt.ylabel('Niveau (m)')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(times, flows, color='green', label='Débit RL')
plt.title('Action de l\'IA')
plt.xlabel('Temps (s)')
plt.ylabel('Débit')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("results/rl_performance.png")
print("Graphique sauvegardé dans 'results/rl_performance.png'")
plt.show()