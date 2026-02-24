import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from src.environment.tank_system import TankSystemEnv
from src.agents.pid_controller import PIDController
from stable_baselines3 import PPO
import os

st.set_page_config(page_title="Industrial RL Control", layout="wide")

st.title("🏭 Contrôle Industriel : PID vs Reinforcement Learning")
st.markdown("""
Ce projet démontre l'utilisation de l'apprentissage par renforcement (PPO) pour contrôler un système de réservoir industriel non-linéaire.
\n**Comparaison avec un régulateur PID classique.**
""")

# Barre latérale pour les paramètres
st.sidebar.header("Paramètres de Simulation")
target_level = st.sidebar.slider("Consigne (Niveau cible)", 1.0, 9.0, 5.0)
pid_kp = st.sidebar.slider("PID - Kp", 0.0, 5.0, 1.5)

if st.button("Lancer la Simulation"):
    # Préparation de l'environnement
    env = TankSystemEnv()
    env.setpoint = target_level # On applique la consigne choisie
    
    # --- Simulation PID ---
    pid = PIDController(kp=pid_kp, ki=0.5, kd=0.1, setpoint=target_level)
    obs, _ = env.reset()
    
    times_p, heights_p, flows_p = [], [], []
    done = False
    while not done:
        h = obs[0] * env.max_height
        action = pid.update(h, env.dt)
        action = np.clip(action, 0, env.max_flow)
        obs, _, terminated, truncated, _ = env.step(np.array([action]))
        done = terminated or truncated
        times_p.append(env.time)
        heights_p.append(h)
        flows_p.append(action)

    # --- Simulation RL ---
    # On vérifie si le modèle existe
    if not os.path.exists("results/rl_tank_model.zip"):
        st.error("Le modèle RL n'est pas entraîné ! Lancez 'python train_rl.py' d'abord.")
    else:
        model = PPO.load("results/rl_tank_model", env=env)
        obs, _ = env.reset()
        env.setpoint = target_level # Reset env with new setpoint
        
        times_r, heights_r, flows_r = [], [], []
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            times_r.append(env.time)
            heights_r.append(obs[0] * env.max_height)
            flows_r.append(action[0])

        # --- Affichage des Graphiques ---
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Comparaison des Niveaux")
            fig, ax = plt.subplots()
            ax.plot(times_p, heights_p, label="PID (Classique)", linewidth=2)
            ax.plot(times_r, heights_r, label="RL (IA)", linestyle='--', linewidth=2)
            ax.axhline(target_level, color='red', linestyle=':', label="Consigne")
            ax.set_xlabel("Temps (s)")
            ax.set_ylabel("Niveau (m)")
            ax.legend()
            ax.grid(True)
            st.pyplot(fig)

        with col2:
            st.subheader("Actions (Débits)")
            fig2, ax2 = plt.subplots()
            ax2.plot(times_p, flows_p, label="Débit PID")
            ax2.plot(times_r, flows_r, label="Débit RL", linestyle='--')
            ax2.set_xlabel("Temps (s)")
            ax2.set_ylabel("Débit (m³/s)")
            ax2.legend()
            ax2.grid(True)
            st.pyplot(fig2)
        
        st.success("Simulation terminée avec succès !")