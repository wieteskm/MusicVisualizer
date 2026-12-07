import os
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pygame

import main
from analysis import FeatureProcessor, Features, RawFeatures, SpectrumAnalyzer
from audio import Player, Track
from visualizer import BAR_COUNT, CircularVisualizer, Settings


class RealtimeTests(unittest.TestCase):
    def test_attack_reaches_target_in_one_60_fps_frame(self) -> None:
        processor = FeatureProcessor(BAR_COUNT)
        raw = RawFeatures(1.0, 1.0, 1.0, np.ones(BAR_COUNT))

        features = processor.process(raw, 1.0 / 60.0, 1.0, Settings().decay)

        self.assertGreater(features.low, 0.95)
        self.assertGreater(features.mid, 0.95)
        self.assertGreater(features.high, 0.95)
        self.assertTrue(np.all(features.bars > 0.95))
        self.assertLessEqual(features.energy, 1.0)

    def test_default_decay_fades_below_40_percent_after_100_ms(self) -> None:
        processor = FeatureProcessor(BAR_COUNT)
        settings = Settings()
        loud = RawFeatures(1.0, 1.0, 1.0, np.ones(BAR_COUNT))
        silent = RawFeatures(0.0, 0.0, 0.0, np.zeros(BAR_COUNT))
        processor.process(loud, 0.1, settings.sensitivity, settings.decay)

        features = processor.process(silent, 0.1, settings.sensitivity, settings.decay)

        self.assertGreater(features.low, 0.3)
        self.assertLess(features.low, 0.4)
        self.assertTrue(np.all(features.bars < 0.4))

    def test_sync_controls_clamp_analysis_without_seeking_audio(self) -> None:
        player = Mock(spec=Player)
        player.track = Track("test.wav", np.zeros(44100, dtype=np.float32), 44100)
        player.position.return_value = 0.5
        player.paused = False
        player.finished = False
        analyzer = SpectrumAnalyzer(44100, n_bars=BAR_COUNT)
        processor = FeatureProcessor(BAR_COUNT)
        clock = Mock()
        clock.tick.return_value = 0
        clock.get_fps.return_value = 237.5
        font = Mock(spec=pygame.font.Font)
        rendered_frames: list[list[str]] = []
        pending_texts: list[str] = []

        def render(text: str, antialias: bool, color: tuple[int, int, int]) -> pygame.Surface:
            pending_texts.append(text)
            return pygame.Surface((1, 1))

        def flip() -> None:
            if pending_texts:
                rendered_frames.append(pending_texts.copy())
                pending_texts.clear()

        font.render.side_effect = render
        key_frames = [
            [pygame.K_k],
            [pygame.K_j, pygame.K_j, pygame.K_d],
            [pygame.K_l, pygame.K_d, pygame.K_h],
            [pygame.K_j] * 201 + [pygame.K_h],
            [pygame.K_k] * 402,
            [pygame.K_l],
        ]
        events = [
            [pygame.event.Event(pygame.KEYDOWN, key=key) for key in keys]
            for keys in key_frames
        ]
        events.append([pygame.event.Event(pygame.QUIT)])
        with (
            patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"}),
            patch.object(main, "Player", return_value=player),
            patch.object(main, "SpectrumAnalyzer", return_value=analyzer),
            patch.object(main, "FeatureProcessor", return_value=processor),
            patch.object(processor, "process", wraps=processor.process) as process,
            patch.object(analyzer, "analyze", wraps=analyzer.analyze) as analyze,
            patch.object(main.pygame.time, "Clock", return_value=clock),
            patch.object(main.pygame.font, "SysFont", return_value=font),
            patch.object(main.pygame.display, "flip", side_effect=flip),
            patch.object(main.pygame.event, "get", side_effect=events),
            patch.object(main.sys, "argv", ["main.py", "test.wav"]),
        ):
            try:
                main.main()
            finally:
                pygame.quit()

        positions = [call.args[1] for call in analyze.call_args_list]
        np.testing.assert_allclose(positions, [0.505, 0.495, 0.5, 0.0, 1.0, 0.5, 0.5])
        self.assertTrue(all(call.args == () for call in clock.tick.call_args_list))
        self.assertTrue(all(call.args[1] > 0.0 for call in process.call_args_list))
        fps_lines = [call.args[0] for call in font.render.call_args_list if "FPS" in call.args[0]]
        self.assertEqual(len(fps_lines), 1)
        self.assertTrue(all("FPS 237.5" in line for line in fps_lines))
        self.assertEqual(len(rendered_frames), len(events))
        self.assertEqual(len(rendered_frames[0]), 2)
        self.assertIn("Spacja:", rendered_frames[0][0])
        self.assertEqual(rendered_frames[0][1], "BPM: --")
        self.assertTrue(any("FPS 237.5" in line for line in rendered_frames[1]))
        self.assertTrue(any("J/K" in line for line in rendered_frames[2]))
        self.assertEqual(len(rendered_frames[3]), 2)
        player.seek.assert_not_called()
        player.play.assert_not_called()

    def test_minimal_view_keeps_file_errors_visible(self) -> None:
        player = Mock(spec=Player)
        player.track = None
        player.load.side_effect = ValueError("Invalid audio")
        font = Mock(spec=pygame.font.Font)
        font.render.return_value = pygame.Surface((1, 1))
        with (
            patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"}),
            patch.object(main, "Player", return_value=player),
            patch.object(main.pygame.font, "SysFont", return_value=font),
            patch.object(main.pygame.event, "get", return_value=[pygame.event.Event(pygame.QUIT)]),
            patch.object(main.sys, "argv", ["main.py", "broken.wav"]),
        ):
            try:
                main.main()
            finally:
                pygame.quit()

        texts = [call.args[0] for call in font.render.call_args_list]
        self.assertTrue(any("Invalid audio" in text for text in texts))
        self.assertIn("BPM: --", texts)
        self.assertFalse(any("FPS" in text for text in texts))

    def test_spectrum_and_rays_keep_their_angles_between_frames(self) -> None:
        visualizer = CircularVisualizer()
        surface = pygame.Surface((300, 300))
        features = Features(0.0, 0.0, 0.5, 0.5, 0.0, 0.0, np.full(BAR_COUNT, 0.5))
        with patch("visualizer.pygame.draw.line", wraps=pygame.draw.line) as line:
            visualizer.draw(surface, features, Settings(), 0.0, 1.0 / 60.0)
            first = line.call_args_list.copy()
            line.reset_mock()
            visualizer.draw(surface, features, Settings(), 1.0, 1.0 / 60.0)
            second = line.call_args_list

        self.assertEqual(len(first), len(second))
        for before, after in zip(first, second):
            self.assertEqual(before.args[2], after.args[2])
        for before, after in zip(first[:BAR_COUNT * 2], second[:BAR_COUNT * 2]):
            self.assertEqual(before.args[3], after.args[3])

    def test_particle_emission_does_not_double_at_120_fps(self) -> None:
        surface = pygame.Surface((300, 300))
        features = Features(0.0, 0.0, 1.0, 0.3, 0.0, 0.0, np.zeros(BAR_COUNT))
        counts = []
        for fps in (60, 120):
            visualizer = CircularVisualizer()
            with patch("visualizer.random.random", side_effect=[0.25] + [0.1] * 6 + [0.75]):
                for frame in range(fps // 60):
                    visualizer.draw(surface, features, Settings(), frame / fps, 1.0 / fps)
            counts.append(len(visualizer.particles))

        self.assertEqual(counts, [6, 6])


if __name__ == "__main__":
    unittest.main()
