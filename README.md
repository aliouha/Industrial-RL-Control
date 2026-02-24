# Industrial-RL-Control

**Comparaison d'un régulateur PID classique et d'un agent par Apprentissage par Renforcement (PPO) pour le contrôle de niveau d'un réservoir industriel.**

Projet réalisé dans le cadre d'un Master en Automatique et Informatique Industrielle.

---

## Présentation

Ce projet illustre une problématique centrale de l'automatique industrielle moderne : **est-il pertinent de remplacer un contrôleur classique (PID) par un agent d'intelligence artificielle ?**

Pour répondre à cette question, un environnement de simulation physique réaliste a été développé autour d'un **système de réservoir non-linéaire** régi par la loi de Torricelli. Deux stratégies de commande y sont implémentées et comparées :

- Un **régulateur PID discret**, réglé manuellement selon les méthodes de l'automatique classique
- Un **agent PPO** (Proximal Policy Optimization), entraîné par apprentissage par renforcement à minimiser l'erreur de suivi de consigne

Une interface web interactive (Streamlit) permet de visualiser et comparer les performances des deux approches en temps réel.

---

## Stack Technique

| Domaine | Technologies |
|---|---|
| Langage | Python 3.10+ |
| Simulation | Gymnasium (OpenAI Gym) |
| Machine Learning | Stable-Baselines3 (PPO) |
| Interface | Streamlit, Matplotlib |
| Théorie | Automatique, Équations différentielles |

---

## Architecture du Projet

```
Industrial-RL-Control/
├── src/
│   ├── environment/
│   │   └── tank_system.py       # Environnement Gymnasium — modèle physique du réservoir
│   ├── agents/
│   │   └── pid_controller.py    # Implémentation du régulateur PID discret
│   └── utils/                   # Outils utilitaires
├── results/                     # Modèles entraînés et graphiques de résultats
├── app.py                       # Interface web Streamlit
├── train_rl.py                  # Script d'entraînement de l'agent PPO
├── run_simulation.py            # Script de test du PID
├── requirements.txt             # Dépendances Python
└── README.md
```

---

## Modèle Physique

Le système simulé est un réservoir industriel à section constante **A**. Sa dynamique est régie par l'équation différentielle non-linéaire suivante :

$$\frac{dh}{dt} = \frac{1}{A} \left( Q_{in} - Q_{out} \right)$$

Le débit de sortie suit la **loi de Torricelli** :

$$Q_{out} = k \cdot \sqrt{h}$$

La non-linéarité introduite par la racine carrée rend le contrôle par méthodes linéaires classiques imprécis aux différents points de fonctionnement, ce qui motive l'exploration d'approches par apprentissage.

---

## Approches de Contrôle

### Régulateur PID

Un contrôleur PID discret est implémenté manuellement. À chaque pas de temps, il calcule la commande (débit d'entrée) à partir de l'erreur entre la consigne et le niveau mesuré :

```
u[k] = Kp·ε[k] + Ki·Te·Σε + Kd/Te·(ε[k] - ε[k-1])
```

### Agent Reinforcement Learning (PPO)

L'algorithme **PPO** de Stable-Baselines3 est utilisé. L'agent observe l'état du système (niveau actuel, erreur) et apprend par essai-erreur à maximiser une récompense basée sur la minimisation de l'erreur de suivi. L'entraînement produit un modèle exporté au format `.zip`.

---

## Installation et Lancement

### 1. Cloner le dépôt

```bash
git clone https://github.com/aliouha/Industrial-RL-Control.git
cd Industrial-RL-Control
```

### 2. Créer et activer l'environnement virtuel

**Windows :**
```bash
python -m venv venv
.\venv\Scripts\activate
```

**Linux / macOS :**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 4. Entraîner l'agent RL

Cette étape génère le modèle `rl_tank_model.zip` dans le dossier `results/`.

```bash
python train_rl.py
```

### 5. Lancer l'interface de comparaison

```bash
streamlit run app.py
```

---

## Résultats

L'interface Streamlit présente deux graphiques de comparaison :

- **Réponse du système** — suivi de consigne par le PID et l'agent RL
- **Signal de commande** — débit d'entrée généré par chaque contrôleur

**Observation principale :** Le PID, correctement réglé, offre une réponse rapide et stable sur ce système mono-variable. L'agent RL démontre une capacité d'adaptation intéressante mais requiert un entraînement plus approfondi pour atteindre la robustesse du PID sur des points de fonctionnement variés. Cette comparaison illustre les compromis réels entre méthodes classiques et apprentissage automatique en contexte industriel.

---

## Auteur

**Aliou Harber**
Master Automatique et Informatique Industrielle

[LinkedIn](https://linkedin.com/in/aliou-harber) · [Portfolio](https://aliou-portfolio.vercel.app) · [GitHub](https://github.com/aliou-harber)

---

*Les contributions et suggestions d'amélioration sont les bienvenues via une Pull Request ou une Issue.*