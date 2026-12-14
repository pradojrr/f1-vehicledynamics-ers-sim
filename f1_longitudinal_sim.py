"""
Offline run: simulates one lap and saves the figures in ./docs.

    python f1_longitudinal_sim.py                 # synthetic lap (no internet)
    python f1_longitudinal_sim.py Monza           # real 2023 qualifying lap via FastF1
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from model import CarParams, DriverParams, simulate, synthetic_lap, resample_uniform


def load_lap(track):
    if track is None:
        return synthetic_lap(), "Synthetic lap"
    import fastf1
    os.makedirs("cache", exist_ok=True)
    fastf1.Cache.enable_cache("cache")
    s = fastf1.get_session(2023, track, "Q")
    s.load(telemetry=True, weather=False, messages=False)
    tel = s.laps.pick_fastest().get_telemetry()
    t = tel["Time"].dt.total_seconds().to_numpy()
    v = tel["Speed"].to_numpy() / 3.6
    return resample_uniform(t, v), f"2023 {track} Q - fastest lap"


def main():
    track = sys.argv[1] if len(sys.argv) > 1 else None
    (t, v_tgt), name = load_lap(track)
    car = CarParams()

    r = simulate(t, v_tgt, car, DriverParams())
    r_naw = simulate(t, v_tgt, car, DriverParams(use_feedforward=False, anti_windup=False))

    print(f"{name}: {t[-1]:.1f} s")
    print(f"Speed tracking RMS error: FF+PI+AW = {r['rms_err_kmh']:.2f} km/h | "
          f"PI only, no AW = {r_naw['rms_err_kmh']:.2f} km/h")
    print(f"MGU-K deployed {r['E_deploy'][-1]/1e6:.2f} MJ, harvested {r['E_harvest'][-1]/1e6:.2f} MJ")
    print(f"Peak inverter junction temperature: {r['T_j'].max():.1f} degC")

    fig, ax = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
    ax[0].plot(t, v_tgt * 3.6, "k--", lw=1.2, label="Target (telemetry)")
    ax[0].plot(t, r["v"] * 3.6, "b", lw=1.6, label=f"FF + PI + anti-windup (RMS {r['rms_err_kmh']:.1f} km/h)")
    ax[0].plot(t, r_naw["v"] * 3.6, "r:", lw=1.4, label=f"PI only, no anti-windup (RMS {r_naw['rms_err_kmh']:.1f} km/h)")
    ax[0].set_ylabel("Speed [km/h]"); ax[0].legend(loc="lower right"); ax[0].set_title(f"Speed tracking - {name}")

    ax[1].plot(t, r["P_ice"] / 1e3, color="gray", label="ICE")
    ax[1].plot(t, r["P_k"] / 1e3, "g", label="MGU-K (+ deploy / - harvest)")
    ax[1].plot(t, -r["P_brake_fric"] / 1e3, "r", alpha=0.6, label="Friction brakes")
    ax[1].set_ylabel("Power [kW]"); ax[1].legend(loc="lower right"); ax[1].set_title("Power split and brake blending")

    ax[2].plot(t, r["E_es"] / 1e6, "g", label="ES energy")
    ax[2].plot(t, r["E_deploy"] / 1e6, "b--", label="Deployed this lap (limit 4 MJ)")
    ax[2].plot(t, r["E_harvest"] / 1e6, "m--", label="Harvested this lap (limit 2 MJ)")
    ax[2].set_ylabel("Energy [MJ]"); ax[2].legend(loc="upper right"); ax[2].set_title("Energy Store")

    ax[3].plot(t, r["T_j"], "r", label="Junction (estimate)")
    ax[3].plot(t, r["T_case"], "orange", label="Case")
    ax[3].axhline(car.T_j_max, color="r", ls=":", label=f"T_j max {car.T_j_max:.0f} degC")
    ax[3].set_ylabel("Temperature [degC]"); ax[3].set_xlabel("Time [s]")
    ax[3].legend(loc="lower right"); ax[3].set_title("MGU-K inverter thermal model (2 nodes)")
    for a in ax: a.grid(True, ls=":")
    plt.tight_layout()

    os.makedirs("docs", exist_ok=True)
    out = os.path.join("docs", "lap_simulation.png")
    plt.savefig(out, dpi=200)
    print(f"Figure saved to {out}")
    if "--show" in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()
