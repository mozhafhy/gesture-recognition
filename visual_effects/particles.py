from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class HeartParticle:
    x: float
    y: float
    velocity_x: float
    velocity_y: float
    size: int
    age: float
    lifetime: float


class HeartConfetti:
    def __init__(self, particle_count: int = 42, seed: int = 17) -> None:
        self.particle_count = particle_count
        self.random = np.random.default_rng(seed)
        self.particles: list[HeartParticle] = []

    def start(self, frame_shape: tuple[int, ...]) -> None:
        height, width = frame_shape[:2]
        self.particles.clear()

        for _ in range(self.particle_count):
            self.particles.append(
                HeartParticle(
                    x=float(self.random.uniform(width * 0.2, width * 0.8)),
                    y=float(self.random.uniform(height * 0.25, height * 0.8)),
                    velocity_x=float(self.random.uniform(-3.5, 3.5)),
                    velocity_y=float(self.random.uniform(-8.0, -2.0)),
                    size=int(self.random.integers(9, 19)),
                    age=0.0,
                    lifetime=float(self.random.uniform(1.8, 3.0)),
                )
            )

    def render(self, frame: np.ndarray, delta_time: float) -> None:
        height, width = frame.shape[:2]
        overlay = frame.copy()
        alive: list[HeartParticle] = []

        for particle in self.particles:
            particle.age += delta_time
            if particle.age >= particle.lifetime:
                continue

            particle.velocity_y += 10.0 * delta_time
            particle.x += particle.velocity_x * delta_time * 30.0
            particle.y += particle.velocity_y * delta_time * 30.0

            progress = particle.age / particle.lifetime
            alpha = min(1.0, (1.0 - progress) * 2.0)
            color = self._color(progress)
            self._draw_heart(
                overlay,
                int(particle.x),
                int(particle.y),
                particle.size,
                color,
            )
            alive.append(particle)

        self.particles = alive
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    @staticmethod
    def _color(progress: float) -> tuple[int, int, int]:
        palette = [
            (80, 80, 255),
            (150, 70, 255),
            (70, 180, 255),
            (210, 100, 255),
            (100, 220, 255),
        ]
        return palette[int(progress * len(palette)) % len(palette)]

    @staticmethod
    def _draw_heart(
        frame: np.ndarray,
        center_x: int,
        center_y: int,
        size: int,
        color: tuple[int, int, int],
    ) -> None:
        half = max(2, size // 2)
        points = np.array(
            [
                (center_x, center_y + half),
                (center_x - size, center_y - half // 2),
                (center_x - size, center_y - half),
                (center_x - half, center_y - size),
                (center_x, center_y - half // 2),
                (center_x + half, center_y - size),
                (center_x + size, center_y - half),
                (center_x + size, center_y - half // 2),
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(frame, [points], color, lineType=cv2.LINE_AA)


class Thunderstorm:
    def __init__(self, seed: int = 23) -> None:
        self.random = np.random.default_rng(seed)
        self.rain: list[tuple[int, int, int]] = []
        self.lightning_frames = 0
        self.flash_frames = 0
        self.frame_counter = 0

    def start(self, frame_shape: tuple[int, ...]) -> None:
        height, width = frame_shape[:2]
        self.rain = [
            (
                int(self.random.integers(0, width)),
                int(self.random.integers(0, height)),
                int(self.random.integers(18, 35)),
            )
            for _ in range(max(90, width // 5))
        ]
        self.lightning_frames = 0
        self.flash_frames = 0
        self.frame_counter = 0

    def render(self, frame: np.ndarray, delta_time: float) -> None:
        del delta_time
        height, width = frame.shape[:2]
        self.frame_counter += 1

        if self.lightning_frames <= 0 and self.frame_counter % 95 == 0:
            self.lightning_frames = 9
            self.flash_frames = 2

        rain_color = (190, 160, 100)
        for index, (x, y, length) in enumerate(self.rain):
            end_y = y + length
            cv2.line(frame, (x, y), (x - 5, end_y), rain_color, 1, cv2.LINE_AA)
            self.rain[index] = (
                (x - 2) % width,
                (y + 22) % height,
                length,
            )

        if self.lightning_frames > 0:
            self._draw_lightning(frame)
            self.lightning_frames -= 1

        if self.flash_frames > 0:
            flash = np.full_like(frame, (225, 235, 255))
            cv2.addWeighted(flash, 0.28, frame, 0.72, 0, frame)
            self.flash_frames -= 1

    def _draw_lightning(self, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        points = [(int(width * 0.72), 0)]
        x = points[0][0]
        y = 0

        while y < height * 0.62:
            x += int(self.random.integers(-45, 46))
            y += int(self.random.integers(35, 75))
            points.append((int(np.clip(x, 0, width - 1)), min(y, height - 1)))

        for start, end in zip(points, points[1:]):
            cv2.line(frame, start, end, (255, 255, 235), 7, cv2.LINE_AA)
            cv2.line(frame, start, end, (255, 255, 255), 2, cv2.LINE_AA)


class DiscoLights:
    def __init__(self) -> None:
        self.elapsed = 0.0

    def start(self, frame_shape: tuple[int, ...]) -> None:
        del frame_shape
        self.elapsed = 0.0

    def render(self, frame: np.ndarray, delta_time: float) -> None:
        self.elapsed += delta_time
        height, width = frame.shape[:2]
        overlay = frame.copy()
        phase = self.elapsed * 4.0

        beam_colors = [
            (255, 50, 180),
            (40, 220, 255),
            (255, 180, 40),
            (180, 70, 255),
        ]

        for index, color in enumerate(beam_colors):
            angle = phase + index * np.pi / 2
            center_x = int(width * (0.5 + 0.45 * np.sin(angle)))
            center_y = int(height * (0.5 + 0.35 * np.cos(angle * 0.7)))
            cv2.circle(overlay, (center_x, center_y), max(35, width // 9), color, -1)

        cv2.addWeighted(overlay, 0.13, frame, 0.87, 0, frame)

        bar_count = 24
        bar_width = max(4, width // (bar_count * 2))
        baseline = height - 12

        for index in range(bar_count):
            wave = abs(np.sin(phase + index * 0.58))
            bar_height = int(height * 0.08 + wave * height * 0.22)
            x = index * width // bar_count
            color = beam_colors[index % len(beam_colors)]
            cv2.rectangle(
                frame,
                (x, baseline - bar_height),
                (min(width - 1, x + bar_width), baseline),
                color,
                -1,
            )
