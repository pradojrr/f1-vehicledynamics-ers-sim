# F1 Longitudinal Dynamics Simulation & Telemetry Analytics Suite

A computational vehicle dynamics toolset combining real FIA track telemetry via the FastF1 API with a numerical Ordinary Differential Equation (ODE) solver. Built to model longitudinal acceleration, aerodynamic load sensitivities, powertrain thermal constraints, and hybrid Energy Recovery System (ERS) State of Charge (SoC).

---

## Technical Architecture

The platform bridges trackside telemetry analysis and vehicle physics modeling:

1. **Longitudinal Dynamics Engine (`f1_longitudinal_sim.py`):** Formulates longitudinal vehicle equations of motion as an ODE system solved via numerical integration (`scipy.integrate.solve_ivp`). Models aerodynamic drag, rolling resistance, downforce scaling, and ERS energy recovery balance.
2. **Interactive Telemetry Dashboard (`app.py`):** Streamlit-based UI for real-time parameter sweeps, driver telemetry overlay (Speed, Throttle, Brake, Gear, DRS), and lap-time sensitivity analysis.

---

## Mathematical Formulation

### 1. Equation of Motion (Longitudinal Direction)

The vehicle net longitudinal acceleration is governed by:

$$m_{eff} \frac{dv}{dt} = F_{tractive} - F_{aero} - F_{roll} - F_{gradient}$$

Where:
- $m_{eff} = m + \frac{\sum I_{rotational}}{r_w^2}$ accounts for vehicle mass and drivetrain rotational inertia.
- $F_{aero} = \frac{1}{2} \rho C_d A v^2$ defines dynamic aerodynamic drag.
- $F_{roll} = C_{rr} (m g + \frac{1}{2} \rho C_l A v^2)$ models load-dependent tire rolling resistance with downforce contribution.

### 2. ERS Power Balance & State of Charge (SoC)

The accumulator energy storage trajectory is integrated over time/distance:

$$\frac{dE_{batt}}{dt} = P_{MGU-K, regen}(t) \cdot \eta_{chg} - \frac{P_{MGU-K, deploy}(t)}{\eta_{dis}} \pm P_{MGU-H}(t)$$

---

## Features & Capabilities

- **Lap Overlay & Delta Comparison:** Synchronize telemetry across multiple drivers and tire compounds to evaluate minimum cornering speeds and braking threshold differences.
- **Parametric Sensitivity Sweeps:** Simulate the impact of drag coefficient variations ($C_d A$) and ballast shifts on top speed and lap-time trade-offs.
- **Thermal & Hybrid Tracking:** Dynamic tracking of hybrid deployment limits throughout high-speed straights.

---

## Quick Start

### Prerequisites
- Python 3.10 or later installed.

### Installation & Run
1. Clone the repository:
   ```bash
   git clone [https://github.com/pradojrr/f1-vehicle-dynamics-ers-sim.git](https://github.com/pradojrr/f1-vehicle-dynamics-ers-sim.git)
   cd f1-vehicle-dynamics-ers-sim