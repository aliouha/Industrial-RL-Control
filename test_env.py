import numpy as np  # <--- J'ai ajouté cette ligne
from src.environment.tank_system import TankSystemEnv

# Création de l'environnement
env = TankSystemEnv()

# Test de réinitialisation
obs, _ = env.reset()
print(f"Observation initiale : {obs}")

# Test d'un pas de temps (on injecte un débit de 2.0)
action = np.array([2.0])
new_obs, reward, _, _, _ = env.step(action)

print(f"Nouvelle observation : {new_obs}")
print(f"Récompense : {reward}")
print("Test réussi ! L'environnement fonctionne.")