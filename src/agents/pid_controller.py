import numpy as np

class PIDController:
    def __init__(self, kp, ki, kd, setpoint):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.setpoint = setpoint
        
        self.integral = 0
        self.prev_error = 0
        
    def update(self, current_value, dt):
        # Calcul de l'erreur
        error = self.setpoint - current_value
        
        # Terme Intégral
        self.integral += error * dt
        
        # Terme Dérivé
        derivative = (error - self.prev_error) / dt
        self.prev_error = error
        
        # Sortie PID
        output = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)
        
        return output