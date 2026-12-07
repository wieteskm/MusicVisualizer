"""Kołowa wizualizacja (pygame). Odbiera gotowe parametry z analysis.Features."""

import math
import random
from dataclasses import dataclass

import pygame

from analysis import Features

PALETTES = {
    "Tęcza": [(255, 60, 60), (255, 220, 60), (60, 255, 100), (60, 220, 255), (90, 90, 255), (255, 60, 220)],
    "Ogień": [(120, 10, 10), (255, 70, 20), (255, 170, 30), (255, 240, 120)],
    "Ocean": [(20, 40, 160), (30, 130, 230), (40, 220, 220), (170, 255, 240)],
    "Neon": [(255, 40, 180), (150, 60, 255), (40, 200, 255), (60, 255, 170)],
}
PALETTE_NAMES = list(PALETTES)

BAR_COUNT = 64  # liczba unikalnych słupków; rysowane lustrzanie (2x)
RAY_COUNT = 72
FLASH_LIFE = 0.6  # s


@dataclass
class Settings:
    sensitivity: float = 1.0
    decay: float = 0.10  # s - czas wygaszania
    scale: float = 1.0
    palette: int = 0
    sync_offset_ms: int = 0


def palette_color(name: str, t: float, brightness: float = 1.0) -> tuple[int, int, int]:
    stops = PALETTES[name]
    t = min(max(t, 0.0), 1.0) * (len(stops) - 1)
    i = min(int(t), len(stops) - 2)
    f = t - i
    b = min(max(brightness, 0.0), 1.0)
    return tuple(int((stops[i][k] + (stops[i + 1][k] - stops[i][k]) * f) * b) for k in range(3))


class CircularVisualizer:
    def __init__(self) -> None:
        self.flash = 0.0
        self.rings: list[float] = []  # wiek każdego rozszerzającego się pierścienia
        self.particles: list[list[float]] = []  # [x, y, vx, vy, życie, kolor]

    def draw(self, surf: pygame.Surface, f: Features, st: Settings, t: float, dt: float) -> None:
        name = PALETTE_NAMES[st.palette]
        w, h = surf.get_size()
        unit = min(w, h) / 2 * st.scale

        if f.beat > 0:
            self.flash = max(self.flash, f.beat)
            self.rings.append(0.0)
        self.flash = max(self.flash - dt * 4.0, 0.0)
        self.rings = [a + dt for a in self.rings if a + dt < FLASH_LIFE]

        shake = self.flash * unit * 0.012
        cx = w // 2 + int(random.uniform(-shake, shake))
        cy = h // 2 + int(random.uniform(-shake, shake))

        tint = palette_color(name, 0.3, 0.12 * f.low)
        surf.fill((6 + tint[0], 6 + tint[1], 12 + tint[2]))

        # centralny okrąg pulsujący z energią basu
        r0 = unit * 0.18 * (1.0 + 0.7 * f.low + 0.2 * self.flash)
        bright = 0.35 + 0.65 * f.low
        pygame.draw.circle(surf, palette_color(name, 0.0, bright * 0.5), (cx, cy), int(r0))
        pygame.draw.circle(surf, palette_color(name, 0.1, bright), (cx, cy), int(r0), max(2, int(unit * 0.015)))

        # pierścień średnich częstotliwości
        mid_r = r0 * 1.2 + unit * 0.02
        pygame.draw.circle(surf, palette_color(name, 0.5, 0.3 + 0.7 * f.mid), (cx, cy), int(mid_r),
                           max(1, int(1 + f.mid * unit * 0.04)))

        # radialne słupki widma (lustrzane: niskie częstotliwości na dole, wysokie na górze)
        inner = mid_r + unit * 0.08
        max_len = unit * 0.6
        total = BAR_COUNT * 2
        thickness = max(2, int(2 * math.pi * inner / total * 0.6))
        for p in range(total):
            i = p if p < BAR_COUNT else total - 1 - p
            v = float(f.bars[i])
            ang = 2 * math.pi * (p + 0.5) / total + math.pi / 2
            cs, sn = math.cos(ang), math.sin(ang)
            length = 2 + v * max_len
            color = palette_color(name, i / (BAR_COUNT - 1), 0.3 + 0.7 * v * (0.5 + 0.5 * f.energy))
            pygame.draw.line(surf, color, (cx + cs * inner, cy + sn * inner),
                             (cx + cs * (inner + length), cy + sn * (inner + length)), thickness)

        # promienie wysokich częstotliwości
        if f.high > 0.05:
            start = inner + max_len * 1.08
            for i in range(RAY_COUNT):
                ang = 2 * math.pi * i / RAY_COUNT
                flicker = 0.4 + 0.6 * abs(math.sin(t * 9.0 + i * 12.9898))
                length = unit * (0.03 + 0.22 * f.high * flicker)
                cs, sn = math.cos(ang), math.sin(ang)
                pygame.draw.line(surf, palette_color(name, 0.95, 0.4 + 0.6 * f.high),
                                 (cx + cs * start, cy + sn * start),
                                 (cx + cs * (start + length), cy + sn * (start + length)), 2)

        # cząsteczki: wyrzucane przy uderzeniach i przy wysokich częstotliwościach
        spawn_chance = min(1.0, f.high * dt * 60.0)
        spawn = (25 if f.beat > 0 else 0) + (int(f.high * 6) if random.random() < spawn_chance else 0)
        for _ in range(spawn):
            a = random.uniform(0, 2 * math.pi)
            speed = unit * random.uniform(0.3, 1.0) * (0.6 + f.energy)
            r = inner + max_len * 0.5
            self.particles.append([cx + math.cos(a) * r, cy + math.sin(a) * r,
                                   math.cos(a) * speed, math.sin(a) * speed,
                                   random.uniform(0.4, 1.0), random.random()])
        del self.particles[:-500]
        alive = []
        for p in self.particles:
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[4] -= dt
            if p[4] > 0:
                alive.append(p)
                pygame.draw.circle(surf, palette_color(name, p[5], min(p[4] * 1.5, 1.0)),
                                   (int(p[0]), int(p[1])), 1 + int(p[4] * 3))
        self.particles = alive

        # rozbłysk: rozszerzające się pierścienie po nagłym wzroście basu
        for age in self.rings:
            k = age / FLASH_LIFE
            r = inner + max_len * 0.3 + k * unit * 0.6
            v = 1.0 - k
            pygame.draw.circle(surf, (int(255 * v), int(255 * v), int(255 * v)), (cx, cy), int(r),
                               max(1, int(4 * v)))
