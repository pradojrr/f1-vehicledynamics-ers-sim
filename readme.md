# F1 Longitudinal Dynamics, ERS Energy & Inverter Thermal Model

A lap-level model of a hybrid F1 car that follows a real speed trace and estimates how the
power unit splits power, how the Energy Store is used, and how hot the MGU-K inverter gets.

![Lap simulation](docs/lap_simulation.png)

## What it models
- **Longitudinal dynamics:** drag, downforce-dependent rolling resistance and tyre grip.
- **Driver model:** acceleration feedforward + PI speed controller with anti-windup (clamping).
  The figure compares it with a plain PI without anti-windup.
- **Actuator limits:** traction limited by grip and by power (ICE + MGU-K 120 kW).
- **Brake blending:** braking power goes to MGU-K regeneration first, friction brakes cover the rest.
- **Energy Store:** 2023 per-lap limits (4 MJ deploy, 2 MJ harvest), MGU-K and inverter efficiencies.
- **Inverter thermal:** two-node model (junction -> case -> coolant) driven by inverter losses.

## Data
Target speed comes from public F1 timing data (FastF1, 2023 qualifying, fastest lap).
This data is low-rate (about 4 Hz) and is interpolated onto a 100 Hz grid, so it is a drive
cycle, not high-resolution car telemetry. A synthetic lap is included to run offline.

## Limitations
Point-mass model; no elevation, tyre thermal model, gear shifts, MGU-H or fuel-flow limit.
Vehicle and power-unit parameters are assumptions for study, not team data.

## Run
```bash
pip install numpy matplotlib streamlit plotly fastf1
python f1_longitudinal_sim.py            # synthetic lap -> docs/lap_simulation.png
python f1_longitudinal_sim.py Monza      # real 2023 Monza qualifying lap
streamlit run app.py                     # interactive dashboard
```
