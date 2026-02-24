import gymnasium as gym
from gymnasium import spaces
import numpy as np

class TankSystemEnv(gym.Env):
    """
    Environnement de simulation d'un réservoir industriel.
    
    But : Maintenir le niveau d'eau (h) à une consigne (setpoint).
    Dynamique : dh/dt = (Q_in - Q_out) / Area
    Avec Q_out proportionnel à la racine carrée de h (Loi de Torricelli).
    """
    
    def __init__(self):
        super(TankSystemEnv, self).__init__()

        # --- Paramètres Physiques du Système ---
        self.area = 1.0         # Surface du réservoir (m²)
        self.max_height = 10.0  # Hauteur max (m)
        self.max_flow = 5.0     # Débit max de la pompe (m³/s)
        self.leak_coeff = 0.5   # Coefficient de fuite (non-linéarité)
        self.dt = 0.1           # Pas de temps (s)
        
        # --- Variables de Simulation ---
        self.h = 0.0            # Niveau actuel
        self.setpoint = 5.0     # Consigne (target)
        self.time = 0.0
        
        # --- Définition des Espaces ML ---
        # Action: Débit d'entrée (Q_in) entre 0 et max_flow
        self.action_space = spaces.Box(low=0, high=self.max_flow, shape=(1,), dtype=np.float32)
        
        # Observation: [Niveau actuel, Consigne, Erreur]
        # Normalisé entre -1 et 1 pour aider le ML
        self.observation_space = spaces.Box(low=-1, high=1, shape=(3,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # On commence à un niveau aléatoire pour généraliser l'apprentissage
        self.h = np.random.uniform(0, 2.0)
        self.time = 0.0
        return self._get_obs(), {}

    def _get_obs(self):
        # Normalisation pour le ML
        norm_h = self.h / self.max_height
        norm_setpoint = self.setpoint / self.max_height
        error = (self.setpoint - self.h) / self.max_height
        return np.array([norm_h, norm_setpoint, error], dtype=np.float32)

    def step(self, action):
        # Récupération de l'action (débit de la pompe)
        q_in = float(action[0])
        
        # Limitation physique (sécurité)
        q_in = np.clip(q_in, 0, self.max_flow)
        
        # --- PHYSIQUE DU SYSTEME (Équation différentielle) ---
        # Loi de Torricelli pour la fuite : Q_out = k * sqrt(h)
        q_out = self.leak_coeff * np.sqrt(self.h)
        
        # Équation du réservoir : dh/dt = (Q_in - Q_out) / A
        dh = (q_in - q_out) / self.area
        self.h += dh * self.dt
        self.h = np.clip(self.h, 0, self.max_height) # Saturation physique
        
        self.time += self.dt
        
        # --- FONCTION DE RÉCOMPENSE (Reward Function) ---
        # C'est ce que l'IA va essayer de maximiser
        error = abs(self.setpoint - self.h)
        reward = -error # Pénalité proportionnelle à l'erreur
        
        # Bonus si on est très proche de la consigne
        if error < 0.1:
            reward += 1.0
            
        # Pénalité si on utilise trop de débit (économie d'énergie)
        reward -= 0.01 * q_in

        # Conditions de fin d'épisode
        terminated = False # On ne s'arrête pas tant qu'on n'a pas réussi ou échoué
        truncated = self.time > 50.0 # Arrêt après 50 secondes de simulation
        
        return self._get_obs(), reward, terminated, truncated, {}

    def render(self):
        # Affichage simple pour le debug
        print(f"Temps: {self.time:.1f}s | Niveau: {self.h:.2f}m | Consigne: {self.setpoint}m")