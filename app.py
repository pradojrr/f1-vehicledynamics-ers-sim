import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import fastf1
import os

st.set_page_config(page_title="F1 Live Telemetry & ERS", layout="wide")
st.title("F1 Real Telemetry & ERS Thermal Dashboard")
st.markdown("Integrates official FIA timing data to validate thermal and longitudinal dynamic models.")

os.makedirs("cache", exist_ok=True)

@st.cache_data(show_spinner=True)
def get_real_telemetry(track_name):
    fastf1.Cache.enable_cache('cache')
    session = fastf1.get_session(2023, track_name, 'Q')
    session.load(telemetry=True, weather=False, messages=False)
    
    fastest_lap = session.laps.pick_fastest()
    tel = fastest_lap.get_telemetry()
    
    t_array = tel['Time'].dt.total_seconds().to_numpy()
    v_array = tel['Speed'].to_numpy() / 3.6
    return t_array, v_array


st.sidebar.header("FIA Data Selection")
track = st.sidebar.selectbox(
    "Select Official Circuit (2023 Quali)", 
    ["Interlagos", "Monza", "Monaco", "Silverstone", "Suzuka", "Spa"]
)

st.sidebar.header("Car Setup & Environment")
CdA = st.sidebar.slider("Aero Drag (CdA) [m²]", 1.0, 2.5, 1.5, step=0.1)
v_wind = st.sidebar.slider("Headwind [m/s]", -10.0, 20.0, 5.0, step=1.0)
T_ambient = st.sidebar.slider("Track/Ambient Temp [°C]", 15.0, 60.0, 30.0, step=1.0)

st.sidebar.header("Powertrain Limits")
Max_Traction = st.sidebar.number_input("Max Traction Force [N]", value=12000)
Max_Regen = st.sidebar.number_input("Max Regen Braking [N]", value=-8000)
Cooling_Efficiency = st.sidebar.slider("Cooling Loop Efficiency", 0.01, 0.15, 0.08, step=0.01)

t, v_target = get_real_telemetry(track)
N = len(t)

m, rho, Crr, g = 798.0, 1.225, 0.015, 9.81
Battery_Capacity = 4.0 * 3.6e6

v_actual, SoC, T_inverter = np.zeros(N), np.zeros(N), np.zeros(N)
SoC[0], T_inverter[0] = 100.0, T_ambient

Kp_driver, Ki_driver, integral_error = 500.0, 10.0, 0.0

for i in range(1, N):
    dt = t[i] - t[i - 1]
    if dt <= 0: dt = 0.001 
    
    error = v_target[i] - v_actual[i - 1]
    integral_error += error * dt
    Force_motor = np.clip((Kp_driver * error) + (Ki_driver * integral_error), Max_Regen, Max_Traction)
    
    F_aero = 0.5 * rho * CdA * ((v_actual[i - 1] + v_wind) ** 2)
    acceleration = (Force_motor - F_aero - (m * g * Crr)) / m
    v_actual[i] = max(0.0, v_actual[i - 1] + acceleration * dt)
    
    P_mech = Force_motor * v_actual[i]
    P_elec = P_mech / 0.95 if Force_motor > 0 else P_mech * 0.90
    SoC[i] = SoC[i - 1] - ((P_elec * dt) / Battery_Capacity) * 100.0
    
    P_loss = abs(P_mech - P_elec)
    T_inverter[i] = T_inverter[i - 1] + (((P_loss * 0.05) - (T_inverter[i - 1] - T_ambient) / Cooling_Efficiency) / 450.0) * dt

# Dashboard de kpis e pilotagem
col1, col2, col3 = st.columns(3)
col1.metric("Top Speed (km/h)", f"{max(v_actual)*3.6:.1f}")
col2.metric("Minimum SoC (%)", f"{min(SoC):.1f}%")
col3.metric("Peak Inverter Temp", f"{max(T_inverter):.1f} °C")

if max(T_inverter) >= 150.0:
    st.error("CRITICAL: Inverter Safe Operating Area (150°C) exceeded!")
elif max(T_inverter) >= 135.0:
    st.warning("WARNING: Powertrain temperatures are marginal.")
else:
    st.success("System operating within stable thermal boundaries.")

fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                    subplot_titles=(f"Speed Tracking: Pole Position Lap - {track}", "Energy Recovery System", "Thermal Dynamics"))

fig.add_trace(go.Scatter(x=t, y=v_target*3.6, name="Real FIA Telemetry", line=dict(color='black', dash='dash')), row=1, col=1)
fig.add_trace(go.Scatter(x=t, y=v_actual*3.6, name="Simulated MBD", line=dict(color='blue', width=2)), row=1, col=1)
fig.add_trace(go.Scatter(x=t, y=SoC, name="SoC %", line=dict(color='green', width=2)), row=2, col=1)
fig.add_trace(go.Scatter(x=t, y=T_inverter, name="Temp", line=dict(color='red', width=2)), row=3, col=1)
fig.add_hline(y=150, line_dash="dot", annotation_text="Limit (150°C)", annotation_position="top right", line_color="red", row=3, col=1)

fig.update_layout(height=800, hovermode="x unified", template="plotly_white")
st.plotly_chart(fig, use_container_width=True)