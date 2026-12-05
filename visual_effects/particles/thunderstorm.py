import itertools
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class RainDrop:
    x: float
    y: float
    speed: float
    length: int
    drift: float
    thickness: int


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

            for start, end in itertools.pairwise(points):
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
        for start, end in itertools.pairwise(points):
            cv2.line(frame, start, end, (255, 255, 235), 5, cv2.LINE_AA)
            cv2.line(frame, start, end, (255, 255, 255), 2, cv2.LINE_AA)
