from dataclasses import dataclass
import math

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


@dataclass
class RainDrop:
    x: float
    y: float
    speed: float
    length: int
    drift: float
    thickness: int


class HeartConfetti:
    PALETTE = [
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

        highlight = frame.copy()
        highlight_center = (
            center_x - max(2, size // 5),
            center_y - max(2, size // 4),
        )
        cv2.ellipse(
            highlight,
            highlight_center,
            (max(2, size // 4), max(2, size // 7)),
            -25,
            0,
            360,
            (245, 225, 255),
            -1,
            cv2.LINE_AA,
        )
        cv2.addWeighted(highlight, 0.32 * alpha, frame, 1.0 - 0.32 * alpha, 0, frame)


class Thunderstorm:
    def __init__(self, seed: int = 23) -> None:
        self.random = np.random.default_rng(seed)
        self.rain: list[RainDrop] = []
        self.lightning_frames = 0
        self.flash_frames = 0
        self.next_lightning_frame = 0
        self.frame_counter = 0
        self.width = 0
        self.height = 0

    def start(self, frame_shape: tuple[int, ...]) -> None:
        self.height, self.width = frame_shape[:2]
        self.rain = [
            self._create_raindrop(initial=True)
            for _ in range(max(260, self.width * self.height // 650))
        ]
        self.lightning_frames = 0
        self.flash_frames = 0
        self.frame_counter = 0
        self._schedule_lightning()

    def render(self, frame: np.ndarray, delta_time: float) -> None:
        self.frame_counter += 1
        if self.frame_counter >= self.next_lightning_frame and self.lightning_frames == 0:
            self.lightning_frames = 7
            self.flash_frames = 2
            self._schedule_lightning()

        for drop in self.rain:
            drop.x += drop.drift * delta_time
            drop.y += drop.speed * delta_time

            start = (int(drop.x), int(drop.y))
            end = (
                int(drop.x - drop.drift * drop.length / drop.speed),
                int(drop.y + drop.length),
            )
            cv2.line(
                frame,
                start,
                end,
                (185, 165, 125),
                drop.thickness,
                cv2.LINE_AA,
            )

            if drop.y > self.height + drop.length:
                replacement = self._create_raindrop(initial=True)
                drop.x = replacement.x
                drop.y = -float(self.random.integers(10, self.height))
                drop.speed = replacement.speed
                drop.length = replacement.length
                drop.drift = replacement.drift
                drop.thickness = replacement.thickness

        if self.lightning_frames > 0:
            self._draw_lightning(frame)
            self.lightning_frames -= 1

        if self.flash_frames > 0:
            flash = np.full_like(frame, (235, 242, 255))
            cv2.addWeighted(flash, 0.34, frame, 0.66, 0, frame)
            self.flash_frames -= 1

    def _create_raindrop(self, initial: bool) -> RainDrop:
        y = float(self.random.uniform(0, self.height)) if initial else -10.0
        return RainDrop(
            x=float(self.random.uniform(0, self.width)),
            y=y,
            speed=float(self.random.uniform(850.0, 1450.0)),
            length=int(self.random.integers(24, 52)),
            drift=float(self.random.uniform(-100.0, -35.0)),
            thickness=int(self.random.choice([1, 1, 2])),
        )

    def _schedule_lightning(self) -> None:
        self.next_lightning_frame = self.frame_counter + int(
            self.random.integers(28, 65)
        )

    def _draw_lightning(self, frame: np.ndarray) -> None:
        for bolt_index in range(2):
            start_x = int(self.random.uniform(0.12, 0.88) * self.width)
            points = [(start_x, 0)]
            x = start_x
            y = 0

            while y < self.height * self.random.uniform(0.55, 0.82):
                x += int(self.random.integers(-55, 56))
                y += int(self.random.integers(30, 70))
                points.append(
                    (int(np.clip(x, 0, self.width - 1)), min(y, self.height - 1))
                )

            for start, end in zip(points, points[1:]):
                cv2.line(frame, start, end, (255, 255, 225), 9, cv2.LINE_AA)
                cv2.line(frame, start, end, (255, 255, 255), 3, cv2.LINE_AA)

            if bolt_index == 0 and len(points) > 2:
                self._draw_branch(frame, points[len(points) // 2])

    def _draw_branch(self, frame: np.ndarray, origin: tuple[int, int]) -> None:
        x, y = origin
        points = [
            origin,
            (int(np.clip(x + 35, 0, self.width - 1)), min(y + 45, self.height - 1)),
            (int(np.clip(x + 12, 0, self.width - 1)), min(y + 95, self.height - 1)),
        ]
        for start, end in zip(points, points[1:]):
            cv2.line(frame, start, end, (255, 255, 235), 5, cv2.LINE_AA)
            cv2.line(frame, start, end, (255, 255, 255), 2, cv2.LINE_AA)


class DiscoLights:
    COLORS = [
        (255, 45, 190),
        (30, 210, 255),
        (80, 255, 80),
        (255, 130, 35),
        (210, 70, 255),
        (255, 245, 70),
    ]

    def __init__(self) -> None:
        self.elapsed = 0.0

    def start(self, frame_shape: tuple[int, ...]) -> None:
        del frame_shape
        self.elapsed = 0.0

    def render(self, frame: np.ndarray, delta_time: float) -> None:
        self.elapsed += delta_time
        height, width = frame.shape[:2]
        overlay = frame.copy()
        light_count = 6
        beam_length = int(height * 0.92)
        fixture_y = max(8, int(height * 0.035))

        for index in range(light_count):
            phase = self.elapsed * 1.35 + index * 1.05
            anchor_x = int((index + 0.5) * width / light_count)
            swing = math.sin(phase) * width * 0.13
            target_x = int(np.clip(anchor_x + swing, 0, width - 1))
            spread = int(width * 0.055)
            color = self.COLORS[index % len(self.COLORS)]

            beam_points = np.array(
                [
                    (anchor_x - 5, fixture_y),
                    (anchor_x + 5, fixture_y),
                    (target_x + spread, beam_length),
                    (target_x - spread, beam_length),
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(overlay, [beam_points], color, cv2.LINE_AA)

            cv2.circle(frame, (anchor_x, fixture_y), max(5, width // 150), (235, 235, 255), -1)
            cv2.circle(frame, (anchor_x, fixture_y), max(3, width // 220), color, -1)

        cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)

        for index in range(light_count):
            anchor_x = int((index + 0.5) * width / light_count)
            color = self.COLORS[index % len(self.COLORS)]
            cv2.circle(frame, (anchor_x, fixture_y), max(3, width // 220), color, -1)
