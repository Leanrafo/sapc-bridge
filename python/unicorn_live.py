"""
unicorn_live.py — Pipeline completo: Unicorn → SAPC → Unity
============================================================
Este es el script que ejecutas el día del hackathon.

Pipeline:
    Unicorn (BrainFlow) → Preprocesamiento (bandpass+notch)
    → SAPC Engine (3 modos) → UDP :5005 → Unity (esfera)

Uso:
    python3 unicorn_live.py --serial UN-2023.01.01
    python3 unicorn_live.py --serial UN-2023.01.01 --mode Cz
    python3 unicorn_live.py --serial UN-2023.01.01 --mode Global --notch 60

Modos:
    SAPC   — Asimetría espectral C3/C4 (lateralización)
    Cz     — Área motora suplementaria (actividad central)
    Global — Esfuerzo global sensorimotor (C3+Cz+C4)

Ctrl+C para detener. Los datos se guardan en ./sessions/
"""

import argparse
import socket
import time
import csv
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, tf2sos, welch
from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds


# =============================================================================
# PREPROCESAMIENTO
# =============================================================================

class Preprocessor:
    def __init__(self, fs=250.0, band_low=8.0, band_high=30.0,
                 notch_freq=50.0, order=4):
        nyq = fs / 2.0
        self.bp_sos = butter(order, [band_low/nyq, band_high/nyq],
                             btype="band", output="sos")
        b, a = iirnotch(notch_freq, 30.0, fs=fs)
        self.notch_sos = tf2sos(b, a)
        self._bp_zi = {}
        self._notch_zi = {}

    def process(self, signal, channel):
        if channel not in self._bp_zi:
            self._bp_zi[channel] = sosfilt_zi(self.bp_sos) * signal[0]
            self._notch_zi[channel] = sosfilt_zi(self.notch_sos) * signal[0]
        out, self._notch_zi[channel] = sosfilt(
            self.notch_sos, signal, zi=self._notch_zi[channel])
        out, self._bp_zi[channel] = sosfilt(
            self.bp_sos, out, zi=self._bp_zi[channel])
        return out


# =============================================================================
# SAPC ENGINE (simplificado para este script)
# =============================================================================

class SAPCEngine:
    MIN_STD = 0.1
    CLIP = 3.0

    def __init__(self, mode="SAPC", buffer_sec=30, window_sec=1.0, fs=250.0):
        self.mode = mode
        self.fs = fs
        self.window = int(window_sec * fs)
        self.buffer = deque(maxlen=max(5, int(buffer_sec / window_sec)))
        self.smoothed = 0.5
        self.last_good = 0.5
        self.alpha = 0.15

    def _power(self, signal):
        freqs, psd = welch(signal, fs=self.fs, nperseg=125,
                           noverlap=93, window="hann", detrend="constant")
        mask = (freqs >= 8) & (freqs <= 30)
        return max(float(np.mean(psd[mask])), 1e-12) if np.any(mask) else 1e-12

    def _quality(self, signal):
        std = float(np.std(signal))
        if std < 0.5: return "DISC"
        if np.ptp(signal) > 500: return "SAT"
        if std > 80: return "NOISY"
        return "OK"

    def process(self, c3, c4, cz=None):
        q_c3 = self._quality(c3)
        q_c4 = self._quality(c4)
        q_cz = self._quality(cz) if cz is not None else "N/A"

        # Si canales primarios están mal, congelar
        if q_c3 != "OK" and q_c4 != "OK" and self.mode == "SAPC":
            return self.last_good, q_c3, q_c4, q_cz, True

        # Calcular métrica según modo
        p_c3 = self._power(c3)
        p_c4 = self._power(c4)

        if self.mode == "SAPC":
            raw = np.log(p_c3) - np.log(p_c4)
        elif self.mode == "Cz":
            p_cz = self._power(cz) if cz is not None else p_c3
            raw = np.log(p_cz)
        else:  # Global
            logs = [np.log(p_c3), np.log(p_c4)]
            if cz is not None:
                logs.append(np.log(self._power(cz)))
            raw = float(np.mean(logs))

        # Z-Score adaptativo
        self.buffer.append(raw)
        if len(self.buffer) < 5:
            return 0.5, q_c3, q_c4, q_cz, False

        arr = np.array(self.buffer)
        std = max(float(np.std(arr)), self.MIN_STD)
        z = float(np.clip((raw - np.mean(arr)) / std, -self.CLIP, self.CLIP))
        norm = 1.0 / (1.0 + np.exp(-z))

        # Suavizado
        self.smoothed = self.alpha * norm + (1 - self.alpha) * self.smoothed
        self.last_good = self.smoothed

        return self.smoothed, q_c3, q_c4, q_cz, False


# =============================================================================
# MAIN
# =============================================================================

def run(serial="", mode="SAPC", udp_ip="127.0.0.1", udp_port=5005,
        notch_freq=50.0):

    print("\n" + "=" * 60)
    print("  SAPC LIVE — Unicorn → Python → Unity")
    print("=" * 60)

    # BrainFlow setup
    params = BrainFlowInputParams()
    if serial:
        params.serial_number = serial

    board_id = BoardIds.UNICORN_BOARD.value
    fs = BoardShim.get_sampling_rate(board_id)
    eeg_channels = BoardShim.get_eeg_channels(board_id)

    # Canales: Fz=0, C3=1, Cz=2, C4=3
    c3_ch = eeg_channels[1]
    cz_ch = eeg_channels[2]
    c4_ch = eeg_channels[3]

    print(f"  Modo: {mode}")
    print(f"  Serial: {serial or 'auto'}")
    print(f"  UDP: {udp_ip}:{udp_port}")
    print(f"  Notch: {notch_freq} Hz")
    print(f"  Canales: C3={c3_ch}, Cz={cz_ch}, C4={c4_ch}")

    # Conectar
    print("\n  Conectando al Unicorn...")
    board = BoardShim(board_id, params)
    try:
        board.prepare_session()
    except Exception as e:
        print(f"  ERROR: {e}")
        return

    board.start_stream()
    print("  [OK] Stream activo")

    # Componentes
    pre = Preprocessor(fs=fs, notch_freq=notch_freq)
    engine = SAPCEngine(mode=mode, fs=fs)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    # Logger
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path("./sessions")
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"sapc_live_{session_id}.csv"
    log_file = open(log_path, "w", newline="")
    log_writer = csv.writer(log_file)
    log_writer.writerow([
        "timestamp", "mode", "output", "q_c3", "q_c4", "q_cz", "frozen"
    ])

    # Buffers
    window = engine.window
    c3_buf = deque(maxlen=window)
    c4_buf = deque(maxlen=window)
    cz_buf = deque(maxlen=window)

    process_every = max(1, int(0.04 * fs))  # 25 Hz
    sample_count = 0

    print(f"  Ventana: {window} muestras ({window/fs:.2f}s)")
    print(f"  Update: ~{fs/process_every:.0f} Hz → Unity")
    print(f"  Log: {log_path}")
    print(f"\n  SISTEMA ACTIVO — Ctrl+C para detener\n")

    try:
        while True:
            # Leer datos disponibles
            data = board.get_current_board_data(1)
            if data.shape[1] == 0:
                time.sleep(0.001)
                continue

            c3_buf.append(data[c3_ch, 0])
            c4_buf.append(data[c4_ch, 0])
            cz_buf.append(data[cz_ch, 0])
            sample_count += 1

            if len(c3_buf) < window:
                continue

            if sample_count % process_every != 0:
                continue

            # Preprocesar
            c3_f = pre.process(np.array(c3_buf), "C3")
            c4_f = pre.process(np.array(c4_buf), "C4")
            cz_f = pre.process(np.array(cz_buf), "Cz")

            # SAPC
            output, q_c3, q_c4, q_cz, frozen = engine.process(
                c3_f, c4_f, cz_f)

            # UDP → Unity
            if not np.isnan(output):
                msg = f"{np.clip(output, 0, 1):.4f}".encode("utf-8")
                sock.sendto(msg, (udp_ip, udp_port))

            # Log
            log_writer.writerow([
                time.time(), mode, f"{output:.4f}",
                q_c3, q_c4, q_cz, int(frozen)
            ])
            log_file.flush()

            # Terminal display
            bar_n = int(output * 30)
            bar = "█" * bar_n + "░" * (30 - bar_n)
            flags = f"{q_c3[0]}{q_cz[0]}{q_c4[0]}"
            frz = "FROZEN" if frozen else "      "
            print(
                f"  [{mode:6s}] {output:.3f} [{bar}] "
                f"{flags} {frz}",
                end="\r"
            )

    except KeyboardInterrupt:
        print(f"\n\n  Detenido. Muestras: {sample_count}")
    finally:
        sock.close()
        log_file.close()
        board.stop_stream()
        board.release_session()
        print(f"  Log guardado: {log_path}")
        print("  Sesión cerrada.\n")


def main():
    parser = argparse.ArgumentParser(
        description="SAPC Live — Unicorn → Unity")
    parser.add_argument("--serial", default="",
                        help="Serial number del Unicorn")
    parser.add_argument("--mode", default="SAPC",
                        choices=["SAPC", "Cz", "Global"],
                        help="Modo SAPC inicial")
    parser.add_argument("--ip", default="127.0.0.1",
                        help="IP de Unity")
    parser.add_argument("--port", type=int, default=5005,
                        help="Puerto UDP")
    parser.add_argument("--notch", type=float, default=50.0,
                        help="Frecuencia notch (50 EU, 60 US)")
    args = parser.parse_args()
    run(args.serial, args.mode, args.ip, args.port, args.notch)


if __name__ == "__main__":
    main()
