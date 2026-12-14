"""
Longitudinal lap model of a hybrid F1 car (2023-style power unit).

The car follows a target speed trace (real FastF1 lap or a synthetic lap)
with a driver model = feedforward + PI with anti-windup. Traction is limited
by tyre grip and by power (ICE + MGU-K); braking is blended between MGU-K
regeneration and friction brakes (brake-by-wire style). The Energy Store (ES)
follows the 2023 per-lap energy rules, and a two-node thermal model estimates
the MGU-K inverter case and junction temperatures.

All parameters are engineering assumptions for study purposes, not team data.
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class CarParams:
    # vehicle and aero
    m: float = 798.0            # kg, minimum mass with driver (2023)
    CdA: float = 1.2            # m^2
    ClA: float = 4.0            # m^2 (downforce)
    Crr: float = 0.015
    mu: float = 1.6             # tyre friction coefficient (lumped)
    rho: float = 1.225          # kg/m^3
    g: float = 9.81
    v_wind: float = 0.0         # m/s, positive = headwind
    # power unit
    P_ice: float = 560e3        # W, assumed ICE power at the wheels
    P_k_max: float = 120e3      # W, MGU-K limit (regulation)
    E_deploy_lap: float = 4e6   # J, ES -> MGU-K per lap (regulation)
    E_harvest_lap: float = 2e6  # J, MGU-K -> ES per lap (regulation)
    E_es_window: float = 4e6    # J, usable ES state-of-charge window
    E_es_start: float = 4e6     # J, ES energy at lap start
    eta_mgu: float = 0.95       # MGU-K efficiency (each direction)
    eta_inv: float = 0.97       # inverter efficiency
    # inverter thermal (two-node: junction -> case -> coolant)
    T_cool: float = 60.0        # degC, coolant inlet
    R_jc: float = 0.012         # K/W, junction-to-case (lumped module)
    R_ca: float = 0.010         # K/W, case-to-coolant
    C_th: float = 2000.0        # J/K, case/heatsink thermal capacity
    T_j_max: float = 150.0      # degC, junction limit


@dataclass
class DriverParams:
    Kp: float = 3000.0          # N per m/s
    Ki: float = 800.0           # N per m
    use_feedforward: bool = True
    anti_windup: bool = True


def resample_uniform(t, v, dt=0.01):
    """FastF1 telemetry is irregular and low-rate: resample onto a uniform grid."""
    t = np.asarray(t, float) - t[0]
    tu = np.arange(0.0, t[-1], dt)
    return tu, np.interp(tu, t, v)


def synthetic_lap(dt=0.01):
    """Plausible lap speed trace (km/h breakpoints) for offline demos/tests."""
    pts_t = [0, 9, 11.5, 15, 18, 26, 28.5, 31, 35, 44, 46.5, 50, 58, 60.5, 64, 70]
    pts_v = [290, 325, 110, 105, 210, 315, 130, 125, 240, 320, 90, 95, 290, 160, 220, 290]
    t = np.arange(0, pts_t[-1], dt)
    v = np.interp(t, pts_t, pts_v) / 3.6
    k = int(0.4 / dt)                                  # smooth the corners a bit
    v = np.convolve(np.pad(v, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid")
    return t, v


def simulate(t, v_target, car: CarParams = None, drv: DriverParams = None):
    car = car or CarParams()
    drv = drv or DriverParams()
    N = len(t)
    out = {k: np.zeros(N) for k in [
        "v", "F_cmd", "P_ice", "P_k", "P_brake_fric", "E_es", "T_case", "T_j",
        "E_deploy", "E_harvest", "saturated"]}
    v = out["v"]
    v[0] = v_target[0]                                 # start at the measured speed (flying lap)
    E_es = car.E_es_start
    T_case = car.T_cool
    E_dep = E_har = 0.0
    integ = 0.0
    out["E_es"][0], out["T_case"][0], out["T_j"][0] = E_es, T_case, T_case

    for i in range(1, N):
        dt = t[i] - t[i - 1]
        vp = v[i - 1]
        vrel = vp + car.v_wind
        F_down = 0.5 * car.rho * car.ClA * vp ** 2
        F_drag = 0.5 * car.rho * car.CdA * vrel * abs(vrel)
        F_roll = car.Crr * (car.m * car.g + F_down)
        F_grip = car.mu * (car.m * car.g + F_down)

        # ---------------- driver: feedforward + PI ----------------
        e = v_target[i] - vp
        F_ff = 0.0
        if drv.use_feedforward:
            a_ref = (v_target[i] - v_target[i - 1]) / dt
            F_ff = car.m * a_ref + F_drag + F_roll
        F_req = F_ff + drv.Kp * e + drv.Ki * integ

        # ---------------- actuator limits ----------------
        k_avail = E_dep < car.E_deploy_lap and E_es > 0
        P_avail = car.P_ice + (car.P_k_max if k_avail else 0.0)
        F_max = min(F_grip, P_avail / max(vp, 1.0))
        F_min = -F_grip
        F = min(max(F_req, F_min), F_max)
        sat = F != F_req
        # anti-windup by clamping: stop integrating while saturated in the same direction
        if not (drv.anti_windup and sat and np.sign(e) == np.sign(F_req - F)):
            integ += e * dt

        # ---------------- power split ----------------
        P_wheel = F * vp
        P_k = P_ice = P_fric = 0.0
        if P_wheel >= 0:
            P_k = min(car.P_k_max, P_wheel) if k_avail else 0.0   # deploy-first strategy
            P_ice = P_wheel - P_k
            P_elec = P_k / (car.eta_mgu * car.eta_inv)
            E_es -= P_elec * dt
            E_dep += P_k * dt
        else:
            P_brk = -P_wheel
            h_avail = E_har < car.E_harvest_lap and E_es < car.E_es_window
            P_h = min(car.P_k_max, P_brk) if h_avail else 0.0     # regen first, friction tops up
            P_k = -P_h
            P_fric = P_brk - P_h
            P_elec = P_h * car.eta_mgu * car.eta_inv
            E_es += P_elec * dt
            E_har += P_h * dt
        E_es = min(max(E_es, 0.0), car.E_es_window)

        # ---------------- inverter thermal (two nodes) ----------------
        P_loss_inv = abs(P_k) / car.eta_mgu * (1 - car.eta_inv)
        T_case += dt * (P_loss_inv - (T_case - car.T_cool) / car.R_ca) / car.C_th
        T_j = T_case + P_loss_inv * car.R_jc

        # ---------------- longitudinal dynamics ----------------
        a = (F - F_drag - F_roll) / car.m
        v[i] = max(vp + a * dt, 0.0)

        out["F_cmd"][i] = F; out["P_ice"][i] = P_ice; out["P_k"][i] = P_k
        out["P_brake_fric"][i] = P_fric; out["E_es"][i] = E_es
        out["T_case"][i] = T_case; out["T_j"][i] = T_j
        out["E_deploy"][i] = E_dep; out["E_harvest"][i] = E_har; out["saturated"][i] = sat

    err = v - v_target
    out["rms_err_kmh"] = float(np.sqrt(np.mean(err ** 2)) * 3.6)
    out["max_err_kmh"] = float(np.max(np.abs(err)) * 3.6)
    return out
