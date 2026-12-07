"""Analiza sygnału audio: FFT, pasma, normalizacja, wygładzanie, detekcja uderzeń.

Moduł nie zależy od pygame, dzięki czemu można go testować osobno.
"""

from dataclasses import dataclass

import numpy as np

BANDS_HZ = {"low": (20.0, 250.0), "mid": (250.0, 4000.0), "high": (4000.0, 16000.0)}
PEAK_FALL_TAU = 4.0  # s - jak szybko maleje zapamiętany szczyt (automatyczne wzmocnienie)
PEAK_FLOOR = 0.02  # poniżej tej wartości sygnał uznawany jest za ciszę
ATTACK_TAU = 0.005  # s - szybkość narastania wygładzonych wartości
EXPANSION = 1.3  # >1 zwiększa kontrast między cichymi a głośnymi fragmentami


@dataclass
class RawFeatures:
    low: float
    mid: float
    high: float
    bars: np.ndarray


@dataclass
class Features:
    """Znormalizowane (0..1) i wygładzone parametry sterujące wizualizacją."""

    low: float
    mid: float
    high: float
    energy: float
    beat: float  # >0 tylko w klatce, w której wykryto nagły wzrost basu
    bpm: float  # szacowane tempo utworu; 0 dopóki brak wystarczającej liczby uderzeń
    bars: np.ndarray


class SpectrumAnalyzer:
    def __init__(self, sample_rate: int, fft_size: int = 2048, n_bars: int = 64,
                 fmin: float = 40.0, fmax: float = 16000.0) -> None:
        self.sample_rate = sample_rate
        self.fft_size = fft_size
        self.window = np.hanning(fft_size).astype(np.float32)
        self.freqs = np.fft.rfftfreq(fft_size, 1.0 / sample_rate)
        nyquist = sample_rate / 2.0

        self.band_slices = {}
        for name, (lo, hi) in BANDS_HZ.items():
            i0 = int(np.searchsorted(self.freqs, lo))
            i1 = int(np.searchsorted(self.freqs, min(hi, nyquist)))
            self.band_slices[name] = slice(i0, max(i1, i0 + 1))

        edges = np.geomspace(fmin, min(fmax, nyquist), n_bars + 1)
        idx = np.searchsorted(self.freqs, edges)
        self.bar_lo = idx[:-1]
        self.bar_hi = np.maximum(idx[1:], self.bar_lo + 1)
        centers = np.sqrt(edges[:-1] * edges[1:])
        self.tilt = (centers / 500.0) ** 0.4  # lekko wyrównuje spadek energii ku górze widma
        self.n_bars = n_bars

    def analyze(self, samples: np.ndarray, position: float) -> RawFeatures:
        n = self.fft_size
        start = int(position * self.sample_rate) - n // 2
        frame = np.zeros(n, dtype=np.float32)
        a, b = max(start, 0), min(start + n, len(samples))
        if b > a:
            frame[a - start:b - start] = samples[a:b]
        mag = np.abs(np.fft.rfft(frame * self.window)) * (4.0 / n)
        power = mag * mag
        band = {name: float(np.sqrt(power[s].mean())) for name, s in self.band_slices.items()}
        bars = np.array([mag[lo:hi].mean() for lo, hi in zip(self.bar_lo, self.bar_hi)])
        return RawFeatures(band["low"], band["mid"], band["high"], bars * self.tilt)


class FeatureProcessor:
    """Normalizacja (automatyczne wzmocnienie), wygładzanie i wykrywanie uderzeń."""

    def __init__(self, n_bars: int) -> None:
        self.peaks = np.full(3, PEAK_FLOOR)
        self.bar_peak = PEAK_FLOOR
        self.smooth = np.zeros(3)
        self.smooth_bars = np.zeros(n_bars)
        self.low_avg = 0.0
        self.cooldown = 0.0
        self.time = 0.0
        self.beat_times: list[float] = []
        self.bpm = 0.0

    def _update_bpm(self) -> None:
        times = self.beat_times
        intervals = [b - a for a, b in zip(times, times[1:]) if 0.25 <= b - a <= 2.0]
        if len(intervals) < 3:
            return
        bpm = 60.0 / float(np.median(intervals[-12:]))
        while bpm < 70.0:
            bpm *= 2.0
        while bpm > 180.0:
            bpm /= 2.0
        self.bpm = bpm

    def _smooth(self, current: np.ndarray, target: np.ndarray, dt: float, decay: float) -> np.ndarray:
        up = 1.0 - np.exp(-dt / ATTACK_TAU)
        down = 1.0 - np.exp(-dt / max(decay, 1e-3))
        return current + (target - current) * np.where(target > current, up, down)

    def process(self, raw: RawFeatures, dt: float, sensitivity: float, decay: float) -> Features:
        fall = np.exp(-dt / PEAK_FALL_TAU)

        # sqrt - kompresja dynamiki zbliżona do odbioru głośności przez ucho
        values = np.sqrt([raw.low, raw.mid, raw.high])
        self.peaks = np.maximum(np.maximum(values, self.peaks * fall), PEAK_FLOOR)
        norm = np.clip(values / self.peaks * sensitivity, 0.0, 1.0) ** EXPANSION

        bar_values = np.sqrt(raw.bars)
        self.bar_peak = max(float(bar_values.max()), self.bar_peak * fall, PEAK_FLOOR)
        bar_norm = np.clip(bar_values / self.bar_peak * sensitivity, 0.0, 1.0) ** EXPANSION

        self.smooth = self._smooth(self.smooth, norm, dt, decay)
        self.smooth_bars = self._smooth(self.smooth_bars, bar_norm, dt, decay)

        # nagły wzrost energii basu względem jej średniej kroczącej
        low_now = float(norm[0])
        onset = low_now - self.low_avg
        self.low_avg += (low_now - self.low_avg) * (1.0 - np.exp(-dt / 0.4))
        self.cooldown -= dt
        self.time += dt
        beat = 0.0
        if onset > 0.2 and low_now > 0.3 and self.cooldown <= 0.0:
            beat = float(min(1.0, 0.5 + onset))
            self.cooldown = 0.18
            self.beat_times.append(self.time)
            del self.beat_times[:-24]
            self._update_bpm()
        elif self.beat_times and self.time - self.beat_times[-1] > 4.0:
            self.beat_times.clear()
            self.bpm = 0.0

        low, mid, high = (float(v) for v in self.smooth)
        return Features(low, mid, high, (low + mid + high) / 3.0, beat, self.bpm, self.smooth_bars.copy())
