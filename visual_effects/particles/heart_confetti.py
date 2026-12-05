import math
from dataclasses import dataclass
from typing import ClassVar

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
    rotation: float
    rotation_speed: float


class HeartConfetti:
    PALETTE: ClassVar = [
        (55, 55, 245),
        (90, 45, 255),
        (180, 55, 245),
        (60, 145, 255),
        (205, 90, 255),
        (75, 205, 255),
    ]

    def __init__(self, particle_count: int = 110, seed: int = 17) -> None:
        self.particle_count = particle_count
        self.random = np.random.default_rng(seed)
        self.particles: list[HeartParticle] = []
        self.spawn_accumulator = 0.0
        self.width = 0
        self.height = 0

    def start(self, frame_shape: tuple[int, ...]) -> None:
        self.height, self.width = frame_shape[:2]
        self.particles.clear()
        self.spawn_accumulator = 0.0

        for _ in range(self.particle_count):
            self.particles.append(self._create_particle(burst=True))

    def render(self, frame: np.ndarray, delta_time: float) -> None:
        self.spawn_accumulator += delta_time * 30.0
        while self.spawn_accumulator >= 1.0:
            self.particles.append(self._create_particle(burst=False))
            self.spawn_accumulator -= 1.0

        alive: list[HeartParticle] = []
        for particle in self.particles:
            particle.age += delta_time
            if particle.age >= particle.lifetime:
                continue

            particle.velocity_y += 360.0 * delta_time
            particle.x += particle.velocity_x * delta_time
            particle.y += particle.velocity_y * delta_time
            particle.rotation += particle.rotation_speed * delta_time

            progress = particle.age / particle.lifetime
            fade = min(1.0, (1.0 - progress) * 3.0)
            self._draw_3d_heart(
                frame,
                int(particle.x),
                int(particle.y),
                particle.size,
                particle.rotation,
                self.PALETTE[int(progress * len(self.PALETTE)) % len(self.PALETTE)],
                fade,
            )
            alive.append(particle)

        self.particles = alive

    def _create_particle(self, burst: bool) -> HeartParticle:
        center_x = self.width * 0.5
        center_y = self.height * 0.58

        if burst:
            velocity_x = float(self.random.uniform(-330.0, 330.0))
            velocity_y = float(self.random.uniform(-520.0, -100.0))
            x = float(self.random.normal(center_x, self.width * 0.12))
            y = float(self.random.normal(center_y, self.height * 0.08))
            size = int(self.random.integers(13, 27))
        else:
            velocity_x = float(self.random.uniform(-100.0, 100.0))
            velocity_y = float(self.random.uniform(-300.0, -80.0))
            x = float(self.random.uniform(self.width * 0.12, self.width * 0.88))
            y = float(self.height + self.random.uniform(0, 35))
            size = int(self.random.integers(12, 24))

        return HeartParticle(
            x=x,
            y=y,
            velocity_x=velocity_x,
            velocity_y=velocity_y,
            size=size,
            age=0.0,
            lifetime=float(self.random.uniform(2.0, 3.4)),
            rotation=float(self.random.uniform(-0.5, 0.5)),
            rotation_speed=float(self.random.uniform(-2.5, 2.5)),
        )

    @staticmethod
    def _heart_points(
        center_x: int,
        center_y: int,
        size: int,
        rotation: float,
    ) -> np.ndarray:
        angles = np.linspace(0, 2 * math.pi, 64, endpoint=False)
        heart_x = 16 * np.sin(angles) ** 3
        heart_y = -(
            13 * np.cos(angles)
            - 5 * np.cos(2 * angles)
            - 2 * np.cos(3 * angles)
            - np.cos(4 * angles)
        )
        scale = size / 32.0
        rotated_x = heart_x * math.cos(rotation) - heart_y * math.sin(rotation)
        rotated_y = heart_x * math.sin(rotation) + heart_y * math.cos(rotation)
        points = np.column_stack(
            (center_x + rotated_x * scale, center_y + rotated_y * scale)
        )
        return np.round(points).astype(np.int32)

    @classmethod
    def _draw_3d_heart(
        cls,
        frame: np.ndarray,
        center_x: int,
        center_y: int,
        size: int,
        rotation: float,
        color: tuple[int, int, int],
        alpha: float,
    ) -> None:
        points = cls._heart_points(center_x, center_y, size, rotation)
        shadow_points = points + np.array([2, 3], dtype=np.int32)
        cv2.fillPoly(frame, [shadow_points], (25, 20, 65), cv2.LINE_AA)
        cv2.fillPoly(frame, [points], color, cv2.LINE_AA)

        highlight_center = (
            center_x - max(2, size // 5),
            center_y - max(2, size // 4),
        )
        radius_x = max(2, size // 4)
        radius_y = max(2, size // 7)
        x1 = max(0, highlight_center[0] - radius_x - 1)
        y1 = max(0, highlight_center[1] - radius_y - 1)
        x2 = min(frame.shape[1], highlight_center[0] + radius_x + 2)
        y2 = min(frame.shape[0], highlight_center[1] + radius_y + 2)

        if x1 < x2 and y1 < y2:
            highlight_roi = frame[y1:y2, x1:x2]
            highlight = highlight_roi.copy()
            local_center = (highlight_center[0] - x1, highlight_center[1] - y1)
            cv2.ellipse(
                highlight,
                local_center,
                (radius_x, radius_y),
                -25,
                0,
                360,
                (245, 225, 255),
                -1,
                cv2.LINE_AA,
            )
            cv2.addWeighted(
                highlight,
                0.32 * alpha,
                highlight_roi,
                1.0 - 0.32 * alpha,
                0,
                dst=highlight_roi,
            )
