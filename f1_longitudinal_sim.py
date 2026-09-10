import os
import numpy as np
import matplotlib.pyplot as plt

# Parâmetros do veículo
m = 798.0  
CdA = 1.5  
rho = 1.225            
Crr = 0.015            
g = 9.81               

# Fatores Ambientais
v_wind = 5.0          
T_ambient = 30.0      

# Limites do Trem de Força 
Max_Traction_Force = 12000.0  
Max_Regen_Force = -8000.0     
Battery_Capacity = 4.0 * 3.6e6 


# Definição da Pista
dt = 0.01                     
t = np.arange(0, 20, dt)       
N = len(t)

# Perfil da Pista 
v_target = np.zeros(N)
v_target[t < 7.0] = 85.0
v_target[(t >= 7.0) & (t < 11.0)] = 22.0
v_target[t >= 11.0] = 75.0


# Motor de Simulação
v_actual = np.zeros(N)     
SoC = np.zeros(N)          
SoC[0] = 100.0             
T_inverter = np.zeros(N)   
T_inverter[0] = T_ambient

# Controlador PI 
Kp_driver = 500.0
Ki_driver = 10.0
integral_error = 0.0

for i in range(1, N):
    error = v_target[i] - v_actual[i - 1]
    integral_error += error * dt
    
    Force_demand = (Kp_driver * error) + (Ki_driver * integral_error)
    
    Force_motor = np.clip(Force_demand, Max_Regen_Force, Max_Traction_Force)
    
    #  Dinâmica Longitudinal 
    F_aero = 0.5 * rho * CdA * ((v_actual[i - 1] + v_wind) ** 2)
    F_roll = m * g * Crr
    
    F_net = Force_motor - F_aero - F_roll
    acceleration = F_net / m
    v_actual[i] = max(0.0, v_actual[i - 1] + acceleration * dt)
    
    P_mech = Force_motor * v_actual[i]
    
    if Force_motor > 0:
        P_elec = P_mech / 0.95 
    else:
        P_elec = P_mech * 0.90  
        
    # Integração de consumo/recuperação no SoC da bateria
    Energy_step = P_elec * dt
    SoC[i] = SoC[i - 1] - (Energy_step / Battery_Capacity) * 100.0
    
    P_loss = abs(P_mech - P_elec)
    dT = (P_loss * 0.002 - (T_inverter[i - 1] - T_ambient) * 0.05) * dt
    T_inverter[i] = T_inverter[i - 1] + dT


# Geração de gráficos e exportação
fig, axs = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

# Subplot 1: Rastreamento de Velocidade
axs[0].plot(t, v_target * 3.6, 'k--', label='Target Speed (Track Profile)', linewidth=1.5)
axs[0].plot(t, v_actual * 3.6, 'b-', label='Actual Speed (Simulated)', linewidth=2)
axs[0].set_title('Vehicle Dynamics: Driver Model Longitudinal Speed Tracking')
axs[0].set_ylabel('Speed [km/h]')
axs[0].grid(True, linestyle=':')
axs[0].legend(loc='lower right')

# Subplot 2: SoC da Bateria e Regeneração
axs[1].plot(t, SoC, 'g-', linewidth=2)
axs[1].set_title('ERS State of Charge (SoC%) - Energy Recovery Dynamics')
axs[1].set_ylabel('Battery SoC [%]')
axs[1].grid(True, linestyle=':')

# Subplot 3: Temperatura do Inversor
axs[2].plot(t, T_inverter, 'r-', linewidth=2)
axs[2].set_title(f'Powertrain Inverter Thermal Dynamics (Ambient: {T_ambient}°C | Headwind: {v_wind} m/s)')
axs[2].set_ylabel('Inverter Temp [°C]')
axs[2].set_xlabel('Time [s]')
axs[2].grid(True, linestyle=':')

plt.tight_layout()

current_dir = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(current_dir, 'docs')
os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(output_dir, 'vehicle_dynamics_ers_plot.png')
plt.savefig(output_path, dpi=300)
plt.show()

print(f"Simulação concluída com sucesso!")
print(f"Arquivo gerado em: {output_path}")