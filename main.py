"""Kołowa wizualizacja muzyki. Uruchomienie: python main.py [plik.wav]"""

import sys
import time

import numpy as np
import pygame

from analysis import FeatureProcessor, RawFeatures, SpectrumAnalyzer
from audio import Player
from visualizer import BAR_COUNT, PALETTE_NAMES, CircularVisualizer, Settings

CONTROL_HINT = "O: plik   Spacja: pauza/wznów   R: restart   H: skróty"
HELP = [
    "O - otwórz plik WAV/MP3 (lub przeciągnij go do okna)",
    "Spacja - pauza   R - od początku   H - ukryj pomoc",
    "Góra/Dół - czułość   Lewo/Prawo - szybkość wygaszania",
    "+/- - skala   C - kolory   Suwak na dole - przewijanie",
    "J/K - obraz później/wcześniej (5 ms)   L - zeruj synchronizację",
    "D - diagnostyka",
]


def ask_for_file() -> str | None:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(title="Wybierz plik audio",
                                      filetypes=[("Pliki audio", "*.wav *.mp3"), ("Wszystkie pliki", "*.*")])
    root.destroy()
    return path or None


def main() -> None:
    pygame.init()
    screen = pygame.display.set_mode((900, 900), pygame.RESIZABLE)
    pygame.display.set_caption("Kołowa wizualizacja muzyki")
    font = pygame.font.SysFont("segoeui,arial", 16)
    clock = pygame.time.Clock()

    player = Player()
    settings = Settings()
    visualizer = CircularVisualizer()
    analyzer: SpectrumAnalyzer | None = None
    processor = FeatureProcessor(BAR_COUNT)
    message = ""
    show_help = False
    show_diagnostics = False
    draw_ms = 0.0
    dragging = False
    drag_frac = 0.0

    def open_file(path: str | None) -> None:
        nonlocal analyzer, processor, message
        if not path:
            return
        try:
            player.load(path)
        except Exception as exc:  # nieobsługiwany lub uszkodzony plik
            message = f"Nie można wczytać pliku: {exc}"
            return
        analyzer = SpectrumAnalyzer(player.track.sample_rate, n_bars=BAR_COUNT)
        processor = FeatureProcessor(BAR_COUNT)
        message = ""

    pygame.display.flip()
    open_file(sys.argv[1] if len(sys.argv) > 1 else ask_for_file())

    start = time.perf_counter()
    previous_frame = start
    running = True
    while running:
        clock.tick()
        frame_start = time.perf_counter()
        frame_ms = (frame_start - previous_frame) * 1000.0
        previous_frame = frame_start
        dt = min(frame_ms / 1000.0, 0.1)
        sw, sh = screen.get_size()
        slider = pygame.Rect(12, sh - 26, sw - 24, 12)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.DROPFILE:
                open_file(event.file)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if player.track and slider.inflate(0, 16).collidepoint(event.pos):
                    dragging = True
                    drag_frac = (event.pos[0] - slider.x) / slider.width
            elif event.type == pygame.MOUSEMOTION and dragging:
                drag_frac = min(max((event.pos[0] - slider.x) / slider.width, 0.0), 1.0)
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1 and dragging:
                dragging = False
                player.seek(drag_frac * player.track.duration)
            elif event.type == pygame.KEYDOWN:
                key = event.key
                if key == pygame.K_ESCAPE:
                    running = False
                elif key == pygame.K_o:
                    open_file(ask_for_file())
                elif key == pygame.K_SPACE:
                    player.toggle_pause()
                elif key == pygame.K_r:
                    player.play()
                elif key == pygame.K_h:
                    show_help = not show_help
                elif key == pygame.K_UP:
                    settings.sensitivity = min(settings.sensitivity + 0.1, 3.0)
                elif key == pygame.K_DOWN:
                    settings.sensitivity = max(settings.sensitivity - 0.1, 0.2)
                elif key == pygame.K_RIGHT:
                    settings.decay = min(settings.decay + 0.05, 1.0)
                elif key == pygame.K_LEFT:
                    settings.decay = max(settings.decay - 0.05, 0.03)
                elif key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    settings.scale = min(settings.scale + 0.1, 1.6)
                elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    settings.scale = max(settings.scale - 0.1, 0.4)
                elif key == pygame.K_c:
                    settings.palette = (settings.palette + 1) % len(PALETTE_NAMES)
                elif key == pygame.K_j:
                    settings.sync_offset_ms -= 5
                elif key == pygame.K_k:
                    settings.sync_offset_ms += 5
                elif key == pygame.K_l:
                    settings.sync_offset_ms = 0
                elif key == pygame.K_d:
                    show_diagnostics = not show_diagnostics

        analysis_start = time.perf_counter()
        if analyzer is not None and player.track is not None:
            analysis_position = min(max(player.position() + settings.sync_offset_ms / 1000.0, 0.0),
                                    player.track.duration)
            raw = analyzer.analyze(player.track.samples, analysis_position)
        else:
            raw = RawFeatures(0.0, 0.0, 0.0, np.zeros(BAR_COUNT))
        features = processor.process(raw, dt, settings.sensitivity, settings.decay)
        analysis_ms = (time.perf_counter() - analysis_start) * 1000.0

        draw_start = time.perf_counter()
        visualizer.draw(screen, features, settings, time.perf_counter() - start, dt)

        lines = []
        if message:
            lines.append(message)
        if show_diagnostics:
            lines.append(f"FPS {clock.get_fps():.1f} | Klatka {frame_ms:.2f} ms | "
                         f"Analiza {analysis_ms:.2f} ms | Rysowanie (poprz.) {draw_ms:.2f} ms")
            lines.append(f"Czułość {settings.sensitivity:.1f} | Wygaszanie {settings.decay:.2f} s | "
                         f"Skala {settings.scale:.1f} | Kolory: {PALETTE_NAMES[settings.palette]} | "
                         f"Sync {settings.sync_offset_ms:+d} ms (+ = wcześniej)")
        for i, line in enumerate(lines):
            screen.blit(font.render(line, True, (200, 200, 210)), (12, 10 + i * 22))

        controls = HELP + [CONTROL_HINT] if show_help else [CONTROL_HINT]
        for i, line in enumerate(controls):
            text = font.render(line, True, (135, 140, 155))
            y = sh - 60 - (len(controls) - 1 - i) * 22
            screen.blit(text, (max(12, (sw - text.get_width()) // 2), y))

        bpm = f"BPM: {features.bpm:.0f}" if features.bpm else "BPM: --"
        text = font.render(bpm, True, (200, 200, 210))
        screen.blit(text, (sw - text.get_width() - 12, 10))

        if player.track:
            frac = drag_frac if dragging else min(player.position() / player.track.duration, 1.0)
            bar = pygame.Rect(slider.x, slider.centery - 2, slider.width, 4)
            pygame.draw.rect(screen, (40, 42, 55), bar, border_radius=2)
            fill = bar.copy()
            fill.width = int(bar.width * frac)
            pygame.draw.rect(screen, (135, 140, 155), fill, border_radius=2)
            pygame.draw.circle(screen, (200, 200, 210), (bar.x + fill.width, bar.centery), 5)

        pygame.display.flip()
        draw_ms = (time.perf_counter() - draw_start) * 1000.0

    pygame.quit()


if __name__ == "__main__":
    main()
