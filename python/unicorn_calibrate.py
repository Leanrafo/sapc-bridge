"""
unicorn_calibrate.py — Calibración SAPC (10 segundos)
=====================================================
Graba 10 segundos de motor imagery y recomienda el mejor modo
(SAPC / Cz / Global) para este sujeto en esta sesión.

Protocolo:
    1. El sujeto cierra los ojos y se relaja (5s)
    2. El sujeto imagina mover la mano derecha (5s)
    3. El sistema compara los 3 modos y recomienda el mejor

Uso:
    python3 unicorn_calibrate.py
    python3 unicorn_calibrate.py --serial UN-2023.01.01
"""

import argparse
import time
import numpy as np
from scipy.signal import welch, butter, sosfilt
from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds


def bandpass(data, low=8.0, high=30.0, fs=250.0, order=4):
    nyq = fs / 2.0
    sos = butter(order, [low / nyq, high / nyq], btype="band", output="sos")
    return sosfilt(sos, data)


def band_power(signal, fs=250.0, low=8.0, high=30.0):
    freqs, psd = welch(signal, fs=fs, nperseg=125, noverlap=93,
                       window="hann", detrend="constant")
    mask = (freqs >= low) & (freqs <= high)
    if not np.any(mask):
        return 1e-12
    return max(float(np.mean(psd[mask])), 1e-12)


def run(serial: str = ""):
    print("\n" + "=" * 60)
    print("  SAPC — Calibración de modo (10 segundos)")
    print("=" * 60 + "\n")

    params = BrainFlowInputParams()
    if serial:
        params.serial_number = serial

    board_id = BoardIds.UNICORN_BOARD.value
    board = BoardShim(board_id, params)

    try:
        board.prepare_session()
    except Exception as e:
        print(f"  ERROR: {e}")
        return

    eeg_channels = BoardShim.get_eeg_channels(board_id)
    # Unicorn: Fz=0, C3=1, Cz=2, C4=3, Pz=4, PO7=5, Oz=6, PO8=7
    c3_idx = eeg_channels[1]
    cz_idx = eeg_channels[2]
    c4_idx = eeg_channels[3]

    fs = BoardShim.get_sampling_rate(board_id)
    board.start_stream()

    # ── FASE 1: Reposo (5 segundos) ──
    print("  ╔══════════════════════════════════════╗")
    print("  ║   FASE 1: REPOSO — Cierra los ojos   ║")
    print("  ╚══════════════════════════════════════╝")
    print("  Grabando 5 segundos de reposo...")

    board.get_board_data()  # limpiar buffer
    time.sleep(5)
    rest_data = board.get_board_data()

    rest_c3 = bandpass(rest_data[c3_idx, :], fs=fs)
    rest_cz = bandpass(rest_data[cz_idx, :], fs=fs)
    rest_c4 = bandpass(rest_data[c4_idx, :], fs=fs)

    print("  [OK] Reposo grabado\n")

    # ── FASE 2: Motor Imagery (5 segundos) ──
    print("  ╔══════════════════════════════════════╗")
    print("  ║  FASE 2: Imagina mover MANO DERECHA  ║")
    print("  ╚══════════════════════════════════════╝")
    print("  Grabando 5 segundos de motor imagery...")

    board.get_board_data()  # limpiar buffer
    time.sleep(5)
    mi_data = board.get_board_data()

    mi_c3 = bandpass(mi_data[c3_idx, :], fs=fs)
    mi_cz = bandpass(mi_data[cz_idx, :], fs=fs)
    mi_c4 = bandpass(mi_data[c4_idx, :], fs=fs)

    print("  [OK] Motor imagery grabado\n")

    # Cleanup
    board.stop_stream()
    board.release_session()

    # ── ANÁLISIS ──
    print("  " + "─" * 50)
    print("  ANÁLISIS DE CALIBRACIÓN")
    print("  " + "─" * 50)

    # Potencias en reposo
    rest_p_c3 = band_power(rest_c3, fs)
    rest_p_cz = band_power(rest_cz, fs)
    rest_p_c4 = band_power(rest_c4, fs)

    # Potencias en motor imagery
    mi_p_c3 = band_power(mi_c3, fs)
    mi_p_cz = band_power(mi_cz, fs)
    mi_p_c4 = band_power(mi_c4, fs)

    # ── Modo SAPC: asimetría ──
    rest_asym = np.log(rest_p_c3) - np.log(rest_p_c4)
    mi_asym   = np.log(mi_p_c3) - np.log(mi_p_c4)
    sapc_change = abs(mi_asym - rest_asym)

    # ── Modo Cz: actividad motora central ──
    cz_change = abs(np.log(mi_p_cz) - np.log(rest_p_cz))

    # ── Modo Global: actividad total ──
    rest_global = np.mean([np.log(rest_p_c3), np.log(rest_p_cz), np.log(rest_p_c4)])
    mi_global   = np.mean([np.log(mi_p_c3), np.log(mi_p_cz), np.log(mi_p_c4)])
    global_change = abs(mi_global - rest_global)

    # Resultados
    print(f"\n  {'Modo':<12} {'Cambio':>10} {'Sensibilidad':>15}")
    print(f"  {'─' * 40}")

    modes = {
        "SAPC":   sapc_change,
        "Cz":     cz_change,
        "Global": global_change,
    }

    best_mode = max(modes, key=modes.get)

    for name, change in modes.items():
        stars = "★" * min(5, int(change / 0.1))
        marker = " ← RECOMENDADO" if name == best_mode else ""
        print(f"  {name:<12} {change:>10.4f} {stars:>15}{marker}")

    print(f"\n  {'─' * 40}")
    print(f"\n  RECOMENDACIÓN: Modo {best_mode}")
    print(f"  Cambio detectado: {modes[best_mode]:.4f}")

    if modes[best_mode] < 0.05:
        print(f"\n  ⚠ ADVERTENCIA: Cambio muy bajo en todos los modos.")
        print(f"    Posibles causas:")
        print(f"    - Electrodos con mal contacto")
        print(f"    - El sujeto no hizo motor imagery efectivo")
        print(f"    - Probar con gel en los electrodos")
        print(f"    Recomendación: repetir calibración con gel.")
    else:
        print(f"\n  ✓ Señal de motor imagery detectada correctamente.")
        print(f"    Puedes usar modo {best_mode} en el hackathon.")

    # Comando para arrancar con el modo recomendado
    mode_map = {"SAPC": "SAPC", "Cz": "Cz", "Global": "Global"}
    print(f"\n  Para arrancar con este modo:")
    print(f"  python3 unicorn_live.py --serial {serial or 'TU_SERIAL'}"
          f" --mode {mode_map[best_mode]}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Calibración SAPC — 10 segundos")
    parser.add_argument("--serial", default="",
                        help="Serial number del Unicorn")
    args = parser.parse_args()
    run(args.serial)


if __name__ == "__main__":
    main()
