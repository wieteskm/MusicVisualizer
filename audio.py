"""Wczytywanie plików audio i odtwarzanie (SoundFile + pygame.mixer)."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pygame
import soundfile as sf


@dataclass
class Track:
    path: str
    samples: np.ndarray  # sygnał mono, float32, zakres [-1, 1]
    sample_rate: int

    @property
    def name(self) -> str:
        return Path(self.path).name

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate


def load_track(path: str) -> Track:
    data, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    return Track(path, data.mean(axis=1), sample_rate)


class Player:
    def __init__(self) -> None:
        pygame.mixer.init()
        self.track: Track | None = None
        self.paused = False
        self.offset = 0.0  # pozycja startu odtwarzania; get_pos liczy od ostatniego play()

    def load(self, path: str) -> None:
        track = load_track(path)
        pygame.mixer.music.load(path)
        self.track = track
        self.play()

    def play(self) -> None:
        if self.track is None:
            return
        pygame.mixer.music.play()
        self.offset = 0.0
        self.paused = False

    def seek(self, seconds: float) -> None:
        if self.track is None:
            return
        seconds = min(max(seconds, 0.0), self.track.duration)
        try:
            pygame.mixer.music.play(start=seconds)
        except pygame.error:  # format bez obsługi przewijania - start od początku
            pygame.mixer.music.play()
            seconds = 0.0
        self.offset = seconds
        self.paused = False

    def toggle_pause(self) -> None:
        if self.track is None:
            return
        if self.paused:
            pygame.mixer.music.unpause()
        else:
            pygame.mixer.music.pause()
        self.paused = not self.paused

    def position(self) -> float:
        """Aktualna pozycja odtwarzania w sekundach."""
        if self.track is None:
            return 0.0
        return self.offset + max(pygame.mixer.music.get_pos(), 0) / 1000.0

    @property
    def finished(self) -> bool:
        return (
            self.track is not None
            and not self.paused
            and not pygame.mixer.music.get_busy()
        )
