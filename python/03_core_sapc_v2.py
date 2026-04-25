"""
03_core_sapc.py v2 — SAPC Core Engine (Fase 3 + auditoría clínica)
==================================================================
Stroke Adaptive Playback Control — Adaptive Effort Control System

Cambios clave vs v1:
    - Preprocesamiento integrado (bandpass + notch + detrend)
    - Arquitectura de fallback de 3 modos con control manual del terapeuta
    - Floor clínico en Z-Score (evita "muerte" del sistema en señal plana)
    - Clipping de Z-Score para evitar explosiones visuales por artefactos
    - Welch correctamente calibrado (segmentos 0.5s, 75% overlap, detrend)
    - Quality Monitor: detecta electrodos desconectados, saturados o ruidosos
    - Logger CSV asíncrono con flush por línea (resistente a crashes)
    - Validación de valores antes de enviar por UDP
    - Cleanup robusto de threads y sockets

Autor: Raph (SAPC Project — g.tech BR41N.io Spring School 2026)

Modos de uso:
    python 03_core_sapc.py sim                       # Simulación → Unity
    python 03_core_sapc.py offline data.fif          # Análisis offline
    python 03_core_sapc.py realtime                  # Unicorn LSL → Unity

Dependencias:
    pip install mne numpy scipy matplotlib
    pip install pylsl   (solo para modo real-time)
"""

from __future__ import annotations

import argparse
import csv
import socket
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, tf2sos, welch


SFREQ_DEFAULT = 250.0

MODE_SAPC = "SAPC"
MODE_CZ = "Cz"
MODE_GLOBAL = "Global"
MODE_FROZEN = "Frozen"

QUALITY_GOOD = "good"
QUALITY_DISCONNECTED = "disconnected"
QUALITY_SATURATED = "saturated"
QUALITY_NOISY = "noisy"
QUALITY_MISSING = "missing"


# =============================================================================
# PREPROCESAMIENTO EN TIEMPO REAL
# =============================================================================

class RealtimePreprocessor:
    """
    Preprocesamiento stateful para streaming:
      - Bandpass Butterworth (8–30 Hz)  → banda μ/β
      - Notch IIR (50 Hz o 60 Hz)        → ruido de red
      - Detrend implícito por el bandpass (elimina DC drift del Unicorn)

    Usa SOS (second-order sections) + estado inicial para evitar transitorios
    al arrancar. Cada canal mantiene su propio estado.
    """

    def __init__(
        self,
        sfreq: float = SFREQ_DEFAULT,
        band_low: float = 8.0,
        band_high: float = 30.0,
        notch_freq: float = 50.0,
        notch_q: float = 30.0,
        order: int = 4,
    ):
        self.sfreq = sfreq

        nyq = sfreq / 2.0
        self.bp_sos = butter(
            order,
            [band_low / nyq, band_high / nyq],
            btype="band",
            output="sos",
        )
        b_notch, a_notch = iirnotch(notch_freq, notch_q, fs=sfreq)
        self.notch_sos = tf2sos(b_notch, a_notch)

        self._bp_state: dict[str, np.ndarray] = {}
        self._notch_state: dict[str, np.ndarray] = {}

    def _init_state(self, channel: str, first_sample: float):
        self._bp_state[channel] = sosfilt_zi(self.bp_sos) * first_sample
        self._notch_state[channel] = sosfilt_zi(self.notch_sos) * first_sample

    def process(self, signal_1d: np.ndarray, channel: str) -> np.ndarray:
        if len(signal_1d) == 0:
            return signal_1d

        if channel not in self._bp_state:
            self._init_state(channel, float(signal_1d[0]))

        filtered, self._notch_state[channel] = sosfilt(
            self.notch_sos, signal_1d, zi=self._notch_state[channel]
        )
        filtered, self._bp_state[channel] = sosfilt(
            self.bp_sos, filtered, zi=self._bp_state[channel]
        )
        return filtered


# =============================================================================
# QUALITY MONITOR
# =============================================================================

def assess_channel_quality(
    signal_1d: Optional[np.ndarray],
    min_std_uv: float = 0.5,
    max_p2p_uv: float = 500.0,
    max_std_uv: float = 80.0,
) -> str:
    """
    Clasifica la calidad de un canal a partir de una ventana corta.
    Unidades esperadas: microvoltios (µV).

    Umbrales calibrados para EEG adulto en reposo/motor imagery:
      - std < 0.5 µV         → electrodo desconectado (señal plana)
      - peak-to-peak > 500 µV → saturación (contacto malo, descarga)
      - std > 80 µV           → artefacto motor o EMG fuerte
    """
    if signal_1d is None or len(signal_1d) == 0:
        return QUALITY_MISSING

    std = float(np.std(signal_1d))
    p2p = float(np.ptp(signal_1d))

    if std < min_std_uv:
        return QUALITY_DISCONNECTED
    if p2p > max_p2p_uv:
        return QUALITY_SATURATED
    if std > max_std_uv:
        return QUALITY_NOISY
    return QUALITY_GOOD


# =============================================================================
# CORE ENGINE
# =============================================================================

class SAPCEngine:
    """
    Motor SAPC con arquitectura de degradación elegante.

    Modos (transición manual por el terapeuta, NO automática):
      - SAPC   : log(P_C3) - log(P_C4)              → lateralización pura
      - Cz     : log(P_Cz)                           → área motora suplementaria
      - Global : mean(log(P_C3), log(P_Cz), log(P_C4)) → esfuerzo global

    Todos los modos usan el mismo Z-Score adaptativo con floor clínico,
    la misma sigmoide y el mismo suavizado exponencial.
    """

    MIN_CLINICAL_STD = 0.1
    ZSCORE_CLIP = 3.0

    def __init__(
        self,
        sfreq: float = SFREQ_DEFAULT,
        band_low: float = 8.0,
        band_high: float = 30.0,
        window_sec: float = 1.0,
        zscore_buffer_sec: float = 30.0,
        smoothing_alpha: float = 0.15,
        initial_mode: str = MODE_SAPC,
    ):
        self.sfreq = sfreq
        self.band_low = band_low
        self.band_high = band_high
        self.window_samples = int(window_sec * sfreq)
        self.smoothing_alpha = smoothing_alpha
        self.mode = initial_mode

        buffer_size = max(5, int(zscore_buffer_sec / window_sec))
        self.buffers = {
            MODE_SAPC: deque(maxlen=buffer_size),
            MODE_CZ: deque(maxlen=buffer_size),
            MODE_GLOBAL: deque(maxlen=buffer_size),
        }

        self.smoothed_value = 0.5
        self.last_good_output = 0.5
        self.is_first_sample = True

    def set_mode(self, mode: str):
        if mode not in (MODE_SAPC, MODE_CZ, MODE_GLOBAL):
            raise ValueError(f"Modo inválido: {mode}")
        self.mode = mode

    def compute_band_power(self, signal_1d: np.ndarray) -> float:
        n = len(signal_1d)
        if n < 8:
            return 1e-12

        nperseg = min(n, int(0.5 * self.sfreq))
        noverlap = int(nperseg * 0.75)

        freqs, psd = welch(
            signal_1d,
            fs=self.sfreq,
            nperseg=nperseg,
            noverlap=noverlap,
            window="hann",
            detrend="constant",
            scaling="density",
        )
        mask = (freqs >= self.band_low) & (freqs <= self.band_high)
        if not np.any(mask):
            return 1e-12

        band_power = float(np.mean(psd[mask]))
        return max(band_power, 1e-12)

    def compute_raw_metric(
        self,
        c3: np.ndarray,
        c4: np.ndarray,
        cz: Optional[np.ndarray] = None,
        mode: Optional[str] = None,
    ) -> tuple[float, dict]:
        active_mode = mode or self.mode

        powers = {
            "P_C3": self.compute_band_power(c3),
            "P_C4": self.compute_band_power(c4),
        }
        if cz is not None:
            powers["P_Cz"] = self.compute_band_power(cz)

        if active_mode == MODE_SAPC:
            raw = np.log(powers["P_C3"]) - np.log(powers["P_C4"])

        elif active_mode == MODE_CZ:
            if "P_Cz" not in powers:
                raise ValueError("Modo Cz requiere el canal Cz")
            raw = np.log(powers["P_Cz"])

        elif active_mode == MODE_GLOBAL:
            logs = [np.log(powers["P_C3"]), np.log(powers["P_C4"])]
            if "P_Cz" in powers:
                logs.append(np.log(powers["P_Cz"]))
            raw = float(np.mean(logs))

        else:
            raise ValueError(f"Modo desconocido: {active_mode}")

        return float(raw), powers

    def normalize_zscore(self, raw: float, mode: str) -> float:
        buffer = self.buffers[mode]
        buffer.append(raw)

        if len(buffer) < 5:
            return 0.5

        arr = np.array(buffer)
        mean = float(np.mean(arr))
        std = float(np.std(arr))

        effective_std = max(std, self.MIN_CLINICAL_STD)
        z = (raw - mean) / effective_std
        z = float(np.clip(z, -self.ZSCORE_CLIP, self.ZSCORE_CLIP))

        return 1.0 / (1.0 + np.exp(-z))

    def smooth(self, value: float) -> float:
        if self.is_first_sample:
            self.smoothed_value = value
            self.is_first_sample = False
        else:
            a = self.smoothing_alpha
            self.smoothed_value = a * value + (1 - a) * self.smoothed_value
        return float(self.smoothed_value)

    def process_window(
        self,
        c3: np.ndarray,
        c4: np.ndarray,
        cz: Optional[np.ndarray] = None,
    ) -> dict:
        quality = {
            "C3": assess_channel_quality(c3),
            "C4": assess_channel_quality(c4),
            "Cz": assess_channel_quality(cz) if cz is not None else QUALITY_MISSING,
        }

        both_primary_bad = (
            quality["C3"] != QUALITY_GOOD and quality["C4"] != QUALITY_GOOD
        )
        if both_primary_bad and self.mode == MODE_SAPC:
            return {
                "output": self.last_good_output,
                "raw": np.nan,
                "normalized": np.nan,
                "powers": {},
                "quality": quality,
                "mode": self.mode,
                "frozen": True,
            }

        raw, powers = self.compute_raw_metric(c3, c4, cz, mode=self.mode)
        normalized = self.normalize_zscore(raw, self.mode)
        output = self.smooth(normalized)

        if all(q == QUALITY_GOOD for q in (quality["C3"], quality["C4"])):
            self.last_good_output = output

        return {
            "output": output,
            "raw": raw,
            "normalized": normalized,
            "powers": powers,
            "quality": quality,
            "mode": self.mode,
            "frozen": False,
        }


# =============================================================================
# LOGGER
# =============================================================================

class SAPCLogger:
    """
    Logger CSV con flush por línea. Si el proceso crashea,
    los datos hasta el último tick están en disco.
    """

    HEADER = [
        "timestamp_unix",
        "mode",
        "raw_metric",
        "normalized",
        "output",
        "p_c3",
        "p_c4",
        "p_cz",
        "quality_c3",
        "quality_c4",
        "quality_cz",
        "frozen",
    ]

    def __init__(self, session_id: Optional[str] = None, log_dir: str = "./sessions"):
        self.session_id = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        directory = Path(log_dir)
        directory.mkdir(exist_ok=True, parents=True)
        self.path = directory / f"sapc_{self.session_id}.csv"

        self._file = open(self.path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self.HEADER)
        self._file.flush()

    def log(self, result: dict):
        powers = result.get("powers", {}) or {}
        quality = result.get("quality", {}) or {}
        self._writer.writerow([
            time.time(),
            result.get("mode", ""),
            result.get("raw", np.nan),
            result.get("normalized", np.nan),
            result.get("output", np.nan),
            powers.get("P_C3", np.nan),
            powers.get("P_C4", np.nan),
            powers.get("P_Cz", np.nan),
            quality.get("C3", ""),
            quality.get("C4", ""),
            quality.get("Cz", ""),
            int(bool(result.get("frozen", False))),
        ])
        self._file.flush()

    def close(self):
        if self._file and not self._file.closed:
            self._file.close()


# =============================================================================
# UDP SENDER
# =============================================================================

class UnityBridge:
    def __init__(self, ip: str = "127.0.0.1", port: int = 5005):
        self.ip = ip
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, value: float, quality=None, frozen=False):
        if np.isnan(value) or np.isinf(value):
            return
        clipped = float(np.clip(value, 0.0, 1.0))
        if quality:
            qc3 = quality.get("C3", "good")
            qcz = quality.get("Cz", "good")
            qc4 = quality.get("C4", "good")
            message = f"{clipped:.4f},{qc3},{qcz},{qc4},{int(frozen)}".encode("utf-8")
        else:
            message = f"{clipped:.4f}".encode("utf-8")
        self.sock.sendto(message, (self.ip, self.port))

    def close(self):
        if self.sock:
            self.sock.close()


# =============================================================================
# MODO OFFLINE
# =============================================================================

def run_offline(fif_path: str, c3_name: str = "C3", c4_name: str = "C4",
                cz_name: str = "Cz"):
    import mne
    import matplotlib.pyplot as plt

    print(f"\n  SAPC Core Engine v2 — Modo OFFLINE")
    print(f"  Archivo: {fif_path}\n")

    raw = mne.io.read_raw_fif(fif_path, preload=True, verbose=False)
    sfreq = raw.info["sfreq"]
    print(f"  sfreq = {sfreq} Hz | canales: {raw.ch_names}\n")

    for name in (c3_name, c4_name):
        if name not in raw.ch_names:
            print(f"  ERROR: canal {name} no encontrado.")
            return

    has_cz = cz_name in raw.ch_names

    c3_data = raw.get_data(picks=[c3_name])[0] * 1e6
    c4_data = raw.get_data(picks=[c4_name])[0] * 1e6
    cz_data = raw.get_data(picks=[cz_name])[0] * 1e6 if has_cz else None

    pre = RealtimePreprocessor(sfreq=sfreq)
    c3_filt = pre.process(c3_data, "C3")
    c4_filt = pre.process(c4_data, "C4")
    cz_filt = pre.process(cz_data, "Cz") if has_cz else None

    engine = SAPCEngine(sfreq=sfreq)
    window = engine.window_samples
    step = max(1, window // 10)

    outputs, raws, qualities = [], [], []
    timestamps = []

    n_windows = (len(c3_filt) - window) // step

    for i in range(n_windows):
        s, e = i * step, i * step + window
        cz_win = cz_filt[s:e] if cz_filt is not None else None
        result = engine.process_window(c3_filt[s:e], c4_filt[s:e], cz_win)
        outputs.append(result["output"])
        raws.append(result["raw"])
        qualities.append(result["quality"]["C3"])
        timestamps.append(s / sfreq)

    print(f"  Ventanas procesadas: {len(outputs)}")
    print(f"  Output: media={np.nanmean(outputs):.3f} std={np.nanstd(outputs):.3f}")
    print(f"  Rango: [{np.nanmin(outputs):.3f}, {np.nanmax(outputs):.3f}]\n")

    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    fig.suptitle("SAPC Core Engine v2 — Validación Offline", fontweight="bold")

    axes[0].plot(timestamps, raws, color="#9C27B0", alpha=0.85)
    axes[0].axhline(0, color="gray", linestyle="--", alpha=0.5)
    axes[0].set_ylabel("Métrica cruda")
    axes[0].set_title("log(P_C3) - log(P_C4)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(timestamps, outputs, color="#4CAF50", linewidth=2)
    axes[1].fill_between(timestamps, 0, outputs, color="#4CAF50", alpha=0.15)
    axes[1].axhline(0.5, color="gray", linestyle="--", alpha=0.5)
    axes[1].set_ylabel("Output → Unity")
    axes[1].set_title("Señal de control (Z-Score + sigmoide + smoothing)")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].grid(alpha=0.3)

    quality_numeric = [1 if q == QUALITY_GOOD else 0 for q in qualities]
    axes[2].plot(timestamps, quality_numeric, color="#FF9800", drawstyle="steps-post")
    axes[2].set_ylabel("C3 quality")
    axes[2].set_yticks([0, 1])
    axes[2].set_yticklabels(["bad", "good"])
    axes[2].set_xlabel("Tiempo (s)")
    axes[2].set_title("Quality Monitor — canal C3")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("sapc_validation_v2.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  Gráfica guardada: sapc_validation_v2.png")


# =============================================================================
# MODO REALTIME
# =============================================================================

def run_realtime(
    c3_index: int = 1,
    c4_index: int = 3,
    cz_index: int = 2,
    udp_ip: str = "127.0.0.1",
    udp_port: int = 5005,
    initial_mode: str = MODE_SAPC,
    notch_freq: float = 50.0,
):
    from pylsl import StreamInlet, resolve_stream

    print(f"\n  SAPC Core Engine v2 — Modo REALTIME")
    print(f"  Esperando stream LSL del Unicorn...\n")

    streams = resolve_stream("type", "EEG", timeout=10.0)
    if not streams:
        print("  ERROR: no hay stream LSL de tipo EEG.")
        return

    inlet = StreamInlet(streams[0], max_buflen=60)
    info = inlet.info()
    sfreq = info.nominal_srate()
    print(f"  Stream: {info.name()} | {sfreq} Hz | {info.channel_count()} canales")
    print(f"  C3={c3_index} Cz={cz_index} C4={c4_index} | Notch={notch_freq} Hz\n")

    pre = RealtimePreprocessor(sfreq=sfreq, notch_freq=notch_freq)
    engine = SAPCEngine(sfreq=sfreq, initial_mode=initial_mode)
    bridge = UnityBridge(udp_ip, udp_port)
    logger = SAPCLogger()

    window = engine.window_samples
    c3_buf = deque(maxlen=window)
    c4_buf = deque(maxlen=window)
    cz_buf = deque(maxlen=window)

    # Procesar cada 40ms → 25 Hz de actualización a Unity
    process_every = max(1, int(0.04 * sfreq))
    sample_count = 0

    print(f"  Ventana = {window} muestras ({window/sfreq:.2f}s)")
    print(f"  Update rate → Unity ≈ {sfreq/process_every:.1f} Hz")
    print(f"  Log: {logger.path}\n  Ctrl+C para detener.\n")

    try:
        while True:
            sample, _ = inlet.pull_sample(timeout=1.0)
            if sample is None:
                print("  [warn] timeout LSL — no hay datos", end="\r")
                continue

            c3_buf.append(sample[c3_index])
            c4_buf.append(sample[c4_index])
            cz_buf.append(sample[cz_index])
            sample_count += 1

            if len(c3_buf) < window:
                continue

            if sample_count % process_every != 0:
                continue

            c3_raw = np.array(c3_buf)
            c4_raw = np.array(c4_buf)
            cz_raw = np.array(cz_buf)

            c3_f = pre.process(c3_raw, "C3")
            c4_f = pre.process(c4_raw, "C4")
            cz_f = pre.process(cz_raw, "Cz")

            result = engine.process_window(c3_f, c4_f, cz_f)
            bridge.send(result["output"], quality=result.get("quality"), frozen=result.get("frozen", False))
            logger.log(result)

            bar_n = int(result["output"] * 30)
            bar = "█" * bar_n + "░" * (30 - bar_n)
            q = result["quality"]
            flags = "".join(
                "✓" if q[ch] == QUALITY_GOOD else "✗"
                for ch in ("C3", "Cz", "C4")
            )
            print(
                f"  [{result['mode']:6s}] {result['output']:.3f} "
                f"[{bar}] C3Cz C4={flags} "
                f"{'FROZEN' if result['frozen'] else '      '}",
                end="\r",
            )

    except KeyboardInterrupt:
        print(f"\n\n  Detenido. Muestras procesadas: {sample_count}")
    finally:
        bridge.close()
        logger.close()


# =============================================================================
# MODO SIMULACIÓN
# =============================================================================

def run_simulation(
    udp_ip: str = "127.0.0.1",
    udp_port: int = 5005,
    duration_sec: int = 60,
    inject_quality_event: bool = True,
):
    print(f"\n  SAPC Core Engine v2 — Modo SIMULACIÓN")
    print(f"  Duración: {duration_sec}s | UDP → {udp_ip}:{udp_port}\n")

    sfreq = SFREQ_DEFAULT
    pre = RealtimePreprocessor(sfreq=sfreq)
    engine = SAPCEngine(sfreq=sfreq)
    bridge = UnityBridge(udp_ip, udp_port)
    logger = SAPCLogger(session_id="sim_" + datetime.now().strftime("%H%M%S"))

    t = np.arange(0, duration_sec, 1.0 / sfreq)
    n = len(t)
    rng = np.random.default_rng(42)

    mu, beta = 10.0, 20.0
    base_c3 = 15 * np.sin(2 * np.pi * mu * t) + 8 * np.sin(2 * np.pi * beta * t)
    base_c4 = 15 * np.sin(2 * np.pi * mu * t) + 8 * np.sin(2 * np.pi * beta * t)
    base_cz = 12 * np.sin(2 * np.pi * mu * t) + 6 * np.sin(2 * np.pi * beta * t)

    c3 = base_c3 + 5 * rng.standard_normal(n)
    c4 = base_c4 + 5 * rng.standard_normal(n)
    cz = base_cz + 4 * rng.standard_normal(n)

    for onset in np.arange(4, duration_sec, 8):
        s, e = int(onset * sfreq), int((onset + 4) * sfreq)
        if e > n: break
        c3[s:e] *= 0.4 + 0.2 * rng.random()

    fatigue = np.ones(n)
    mid = n // 2
    fatigue[mid:] = np.linspace(1.0, 0.7, n - mid)
    c3 *= fatigue
    c4 *= fatigue
    cz *= fatigue

    if inject_quality_event:
        disc_start = int(30 * sfreq)
        disc_end = int(33 * sfreq)
        c3[disc_start:disc_end] = rng.standard_normal(disc_end - disc_start) * 0.2
        print(f"  [evento] C3 desconectado 30–33s para probar Quality Monitor\n")

    window = engine.window_samples
    step = max(1, int(0.04 * sfreq))

    try:
        for i in range(0, n - window, step):
            t0 = time.perf_counter()

            c3_f = pre.process(c3[i:i + window], "C3")
            c4_f = pre.process(c4[i:i + window], "C4")
            cz_f = pre.process(cz[i:i + window], "Cz")

            result = engine.process_window(c3_f, c4_f, cz_f)
            bridge.send(result["output"], quality=result.get("quality"), frozen=result.get("frozen", False))
            logger.log(result)

            bar_n = int(result["output"] * 30)
            bar = "█" * bar_n + "░" * (30 - bar_n)
            q = result["quality"]
            flags = "".join(
                "✓" if q[ch] == QUALITY_GOOD else "✗"
                for ch in ("C3", "Cz", "C4")
            )
            print(
                f"  {i/sfreq:6.1f}s [{result['mode']:6s}] "
                f"{result['output']:.3f} [{bar}] {flags} "
                f"{'FROZEN' if result['frozen'] else '      '}",
                end="\r",
            )

            elapsed = time.perf_counter() - t0
            sleep_t = (step / sfreq) - elapsed
            if sleep_t > 0:
                time.sleep(sleep_t)

    except KeyboardInterrupt:
        pass

    print(f"\n\n  Simulación completada. Log: {logger.path}")
    bridge.close()
    logger.close()


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="SAPC Core Engine v2")
    sub = parser.add_subparsers(dest="mode")

    p_off = sub.add_parser("offline", help="Procesar archivo .fif")
    p_off.add_argument("fif_path")
    p_off.add_argument("--c3", default="C3")
    p_off.add_argument("--c4", default="C4")
    p_off.add_argument("--cz", default="Cz")

    p_rt = sub.add_parser("realtime", help="Unicorn LSL → Unity")
    p_rt.add_argument("--c3-index", type=int, default=1)
    p_rt.add_argument("--cz-index", type=int, default=2)
    p_rt.add_argument("--c4-index", type=int, default=3)
    p_rt.add_argument("--ip", default="127.0.0.1")
    p_rt.add_argument("--port", type=int, default=5005)
    p_rt.add_argument("--sapc-mode", default=MODE_SAPC,
                      choices=[MODE_SAPC, MODE_CZ, MODE_GLOBAL])
    p_rt.add_argument("--notch", type=float, default=50.0,
                      help="50 (EU) o 60 (US)")

    p_sim = sub.add_parser("sim", help="Simulación sintética → Unity")
    p_sim.add_argument("--ip", default="127.0.0.1")
    p_sim.add_argument("--port", type=int, default=5005)
    p_sim.add_argument("--duration", type=int, default=60)
    p_sim.add_argument("--no-quality-event", action="store_true")

    args = parser.parse_args()

    if args.mode == "offline":
        run_offline(args.fif_path, args.c3, args.c4, args.cz)
    elif args.mode == "realtime":
        run_realtime(
            c3_index=args.c3_index,
            cz_index=args.cz_index,
            c4_index=args.c4_index,
            udp_ip=args.ip,
            udp_port=args.port,
            initial_mode=args.sapc_mode,
            notch_freq=args.notch,
        )
    elif args.mode == "sim":
        run_simulation(
            udp_ip=args.ip,
            udp_port=args.port,
            duration_sec=args.duration,
            inject_quality_event=not args.no_quality_event,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
