import os
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from model import CarParams, DriverParams, simulate, synthetic_lap, resample_uniform

st.set_page_config(page_title="F1 Lap Energy & Thermal Model", layout="wide")

C_TGT, C_SIM, C_REF = "#9aa0a6", "#4c9be8", "#e8834c"      # target, simulated, comparison
C_ICE, C_K, C_BRK = "#9aa0a6", "#3ccf7a", "#e8544c"
TRACKS = ["Synthetic lap (offline)", "Monza", "Silverstone", "Spa-Francorchamps",
          "Suzuka", "São Paulo", "Monaco"]


@st.cache_data(show_spinner="Loading lap...")
def get_lap(track):
    if track == TRACKS[0]:
        return synthetic_lap()
    import fastf1
    os.makedirs("cache", exist_ok=True)
    fastf1.Cache.enable_cache("cache")
    s = fastf1.get_session(2023, track, "Q")
    s.load(telemetry=True, weather=False, messages=False)
    tel = s.laps.pick_fastest().get_telemetry()
    t = tel["Time"].dt.total_seconds().to_numpy()
    v = tel["Speed"].to_numpy() / 3.6
    return resample_uniform(t, v)      # irregular ~4 Hz samples -> uniform 100 Hz grid


def base_fig(title, ytitle, height=380):
    f = go.Figure()
    f.update_layout(title=title, height=height, hovermode="x unified",
                    margin=dict(l=10, r=10, t=50, b=10),
                    legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"),
                    xaxis_title="Time [s]", yaxis_title=ytitle)
    return f


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Lap")
    track = st.selectbox("2023 qualifying, fastest lap", TRACKS, index=0,
                         help="Real laps need a free formula1.com account (FastF1 login).")
    with st.expander("Car & environment", expanded=True):
        CdA = st.slider("Drag area CdA [m²]", 0.8, 1.8, 1.2, 0.05)
        ClA = st.slider("Downforce area ClA [m²]", 2.0, 6.0, 4.0, 0.1)
        mu = st.slider("Tyre friction coefficient", 1.2, 2.0, 1.6, 0.05)
        v_wind = st.slider("Headwind [m/s]", -10.0, 15.0, 0.0, 1.0)
    with st.expander("Power unit"):
        P_ice = st.slider("ICE power [kW]", 450, 650, 560, 10) * 1e3
        E_start = st.slider("ES energy at lap start [MJ]", 0.0, 4.0, 4.0, 0.1) * 1e6
    with st.expander("Inverter thermal"):
        T_cool = st.slider("Coolant temperature [°C]", 40.0, 90.0, 60.0, 1.0)
        R_ca = st.slider("Case-to-coolant resistance [K/W]", 0.005, 0.030, 0.010, 0.001, format="%.3f")
    with st.expander("Driver controller", expanded=True):
        use_ff = st.checkbox("Acceleration feedforward", True)
        use_aw = st.checkbox("Anti-windup (clamping)", True)
        compare = st.checkbox("Overlay plain PI without anti-windup", True)

# ------------------------------------------------------------------ simulation
t, v_tgt = get_lap(track)
car = CarParams(CdA=CdA, ClA=ClA, mu=mu, v_wind=v_wind, P_ice=P_ice,
                E_es_start=E_start, T_cool=T_cool, R_ca=R_ca)
r = simulate(t, v_tgt, car, DriverParams(use_feedforward=use_ff, anti_windup=use_aw))
r0 = simulate(t, v_tgt, car, DriverParams(use_feedforward=False, anti_windup=False)) if compare else None

# ------------------------------------------------------------------ header + KPIs
st.title("F1 Lap Energy & Thermal Model")
st.caption("Point-mass lap model · feedforward + PI driver · grip/power-limited traction · "
           "MGU-K / friction brake blending (2023 ERS rules) · two-node inverter thermal model. "
           "Parameters are study assumptions, not team data.")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Speed tracking RMS error", f"{r['rms_err_kmh']:.1f} km/h",
          delta=f"{r['rms_err_kmh'] - r0['rms_err_kmh']:+.1f} vs plain PI" if compare else None,
          delta_color="inverse")
k2.metric("MGU-K deployed", f"{r['E_deploy'][-1]/1e6:.2f} / 4.00 MJ")
k3.metric("MGU-K harvested", f"{r['E_harvest'][-1]/1e6:.2f} / 2.00 MJ")
margin = car.T_j_max - r["T_j"].max()
k4.metric("Peak junction temperature", f"{r['T_j'].max():.1f} °C",
          delta=f"{margin:.1f} °C margin", delta_color="normal" if margin > 15 else "inverse")

if margin <= 0:
    st.error(f"Junction temperature limit ({car.T_j_max:.0f} °C) exceeded.")
elif margin < 15:
    st.warning(f"Junction temperature within {margin:.0f} °C of the {car.T_j_max:.0f} °C limit.")

# ------------------------------------------------------------------ plots
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Speed tracking", "Power & braking", "Energy Store", "Inverter thermal", "Model"])

with tab1:
    f = base_fig("Target vs simulated speed", "Speed [km/h]", 420)
    f.add_scatter(x=t, y=v_tgt*3.6, name="Target", line=dict(color=C_TGT, dash="dash"))
    if compare:
        f.add_scatter(x=t, y=r0["v"]*3.6, name="Plain PI, no anti-windup", line=dict(color=C_REF, dash="dot"))
    f.add_scatter(x=t, y=r["v"]*3.6, name="Simulated", line=dict(color=C_SIM, width=2.5))
    st.plotly_chart(f, use_container_width=True)
    g = base_fig("Tracking error", "Error [km/h]", 260)
    if compare:
        g.add_scatter(x=t, y=(r0["v"]-v_tgt)*3.6, name="Plain PI", line=dict(color=C_REF))
    g.add_scatter(x=t, y=(r["v"]-v_tgt)*3.6, name="Simulated", line=dict(color=C_SIM))
    st.plotly_chart(g, use_container_width=True)

with tab2:
    f = base_fig("Power split and brake blending", "Power [kW]", 480)
    f.add_scatter(x=t, y=r["P_ice"]/1e3, name="ICE", line=dict(color=C_ICE))
    f.add_scatter(x=t, y=r["P_k"]/1e3, name="MGU-K (+deploy / −harvest)", line=dict(color=C_K, width=2.5))
    f.add_scatter(x=t, y=-r["P_brake_fric"]/1e3, name="Friction brakes", line=dict(color=C_BRK),
                  fill="tozeroy", fillcolor="rgba(232,84,76,0.15)")
    st.plotly_chart(f, use_container_width=True)
    st.caption("Braking power goes to MGU-K regeneration first (up to 120 kW, while the 2 MJ harvest "
               "allowance lasts); friction brakes cover the rest — the brake-by-wire blending principle.")

with tab3:
    f = base_fig("Energy Store usage over the lap", "Energy [MJ]", 480)
    f.add_scatter(x=t, y=r["E_es"]/1e6, name="ES energy", line=dict(color=C_K, width=2.5))
    f.add_scatter(x=t, y=r["E_deploy"]/1e6, name="Deployed", line=dict(color=C_SIM, dash="dot"))
    f.add_scatter(x=t, y=r["E_harvest"]/1e6, name="Harvested", line=dict(color="#b07be8", dash="dot"))
    f.add_hline(y=4, line_dash="dash", line_color=C_SIM, annotation_text="Deploy limit 4 MJ")
    f.add_hline(y=2, line_dash="dash", line_color="#b07be8", annotation_text="Harvest limit 2 MJ")
    st.plotly_chart(f, use_container_width=True)

with tab4:
    f = base_fig("MGU-K inverter temperatures", "Temperature [°C]", 480)
    f.add_scatter(x=t, y=r["T_j"], name="Junction (estimate)", line=dict(color=C_BRK, width=2.5))
    f.add_scatter(x=t, y=r["T_case"], name="Case", line=dict(color="#e8b04c"))
    f.add_hline(y=car.T_j_max, line_dash="dot", line_color=C_BRK, annotation_text=f"T_j max {car.T_j_max:.0f} °C")
    st.plotly_chart(f, use_container_width=True)

with tab5:
    st.markdown("**Longitudinal dynamics**")
    st.latex(r"m\dot v = F - \tfrac12\rho C_dA\,(v+v_w)^2 - C_{rr}\,(mg + \tfrac12\rho C_lA\,v^2)")
    st.markdown("**Driver (speed controller)** — feedforward + PI, clamped integrator")
    st.latex(r"F_{req} = m\dot v_{ref} + F_{drag} + F_{roll} + K_p e + K_i\!\int e\,dt")
    st.markdown("**Actuator limits**")
    st.latex(r"-\mu(mg+F_{down}) \le F \le \min\!\left(\mu(mg+F_{down}),\ \frac{P_{ICE}+P_K}{v}\right)")
    st.markdown("**Inverter thermal (two nodes)**")
    st.latex(r"C_{th}\dot T_c = P_{loss} - \frac{T_c-T_{cool}}{R_{ca}},\qquad T_j = T_c + P_{loss}R_{jc}")
    st.markdown("**Limitations:** point mass; no elevation, gear shifts, tyre thermal model, MGU-H "
                "or fuel-flow limit. FastF1 data is ~4 Hz, interpolated to 100 Hz — a drive cycle, "
                "not high-resolution telemetry.")
