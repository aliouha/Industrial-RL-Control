import numpy as np
import matplotlib.pyplot as plt
from src.environment.tank_system import TankSystemEnv
from src.agents.pid_controller import PIDController

# --- Configuration ---
env = TankSystemEnv()
pid = PIDController(kp=1.5, ki=0.5, kd=0.1, setpoint=env.setpoint)

# --- Boucle de Simulation ---
obs, _ = env.reset()
done = False

# Listes pour stocker les données pour les graphiques
times = []
heights = []
setpoints = []
flows = []

total_reward = 0

print("Démarrage de la simulation PID...")

while not done:
    # L'état actuel (hauteur normalisée -> hauteur réelle)
    current_h = obs[0] * env.max_height
    
    # Calcul de l'action via PID
    action = pid.update(current_h, env.dt)
    
    # On s'assure que l'action est dans les limites physiques (0 à max_flow)
    action = np.clip(action, 0, env.max_flow)
    
    # Exécution d'un pas dans l'environnement
    # Gymnasium attend une action sous forme de tableau numpy
    obs, reward, terminated, truncated, _ = env.step(np.array([action]))
    
    total_reward += reward
    done = terminated or truncated
    
    # Sauvegarde pour graphique
    times.append(env.time)
    heights.append(current_h)
    setpoints.append(env.setpoint)
    flows.append(action)

print(f"Simulation terminée. Récompense totale PID : {total_reward:.2f}")

# --- Affichage des Résultats ---
plt.figure(figsize=(12, 5))

# Graphique 1 : Niveau d'eau
plt.subplot(1, 2, 1)
plt.plot(times, heights, label='Niveau Réel (h)', linewidth=2)
plt.plot(times, setpoints, 'r--', label='Consigne (Target)')
plt.title('Réponse du Système (PID)')
plt.xlabel('Temps (s)')
plt.ylabel('Niveau (m)')
plt.legend()
plt.grid(True)

# Graphique 2 : Débit (Action)
plt.subplot(1, 2, 2)
plt.plot(times, flows, 'g', label='Débit Appliqué (Action)')
plt.title('Commande (Débit entrant)')
plt.xlabel('Temps (s)')
plt.ylabel('Débit (m³/s)')
plt.legend()
plt.grid(True)

plt.tight_layout()

# Sauvegarde et affichage
plt.savefig("results/pid_performance.png")
print("Graphique sauvegardé dans 'results/pid_performance.png'")
plt.show()