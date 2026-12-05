import math
from typing import ClassVar

import cv2
import numpy as np


class DiscoLights:
    COLORS: ClassVar = [
        (255, 35, 210),
        (20, 220, 255),
        (80, 255, 65),
        (255, 115, 20),
        (210, 55, 255),
        (255, 245, 45),
        (35, 90, 255),
        (70, 255, 210),
    ]

    def __init__(self) -> None:
        self.elapsed = 0.0

    def start(self, frame_shape: tuple[int, ...]) -> None:
        del frame_shape
        self.elapsed = 0.0

    def render(self, frame: np.ndarray, delta_time: float) -> None:
        self.elapsed += delta_time
        height, width = frame.shape[:2]
        scale = 0.25
        small_width = max(1, round(width * scale))
        small_height = max(1, round(height * scale))
        fixture_count = 10
        fixture_y = max(2, int(small_height * 0.025))
        beam_end_y = small_height
        glow = np.zeros((small_height, small_width, 3), dtype=np.uint8)
        beams = np.zeros_like(glow)

        for index in range(fixture_count):
            phase = self.elapsed * 2.8 + index * 1.17
            anchor_x = int((index + 0.5) * small_width / fixture_count)
            sweep = math.sin(phase) * small_width * 0.28
            target_x = int(np.clip(anchor_x + sweep, 0, small_width - 1))
            color = self.COLORS[
                int(self.elapsed * 3.2 + index * 1.7) % len(self.COLORS)
            ]
            spread = max(2, int(small_width * (
                0.045 + 0.025 * (0.5 + 0.5 * math.sin(phase * 1.6))
            )))

            outer_beam = np.array(
                [
                    (anchor_x - 1, fixture_y),
                    (anchor_x + 1, fixture_y),
                    (target_x + spread, beam_end_y),
                    (target_x - spread, beam_end_y),
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(beams, [outer_beam], color, cv2.LINE_AA)

            inner_beam = np.array(
                [
                    (anchor_x, fixture_y),
                    (anchor_x + 1, fixture_y),
                    (target_x + max(1, spread // 5), beam_end_y),
                    (target_x - max(1, spread // 5), beam_end_y),
                ],
                dtype=np.int32,
            )
            brighter_color = tuple(min(255, channel + 45) for channel in color)
            cv2.fillPoly(glow, [inner_beam], brighter_color, cv2.LINE_AA)

            for ray_offset in (-0.55, 0.0, 0.55):
                ray_target = int(
                    np.clip(target_x + spread * ray_offset, 0, small_width - 1)
                )
                ray_color = tuple(min(255, channel + 70) for channel in color)
                cv2.line(
                    glow,
                    (anchor_x, fixture_y),
                    (ray_target, beam_end_y),
                    ray_color,
                    1,
                    cv2.LINE_AA,
                )

        blur_size = max(3, (min(small_width, small_height) // 18) | 1)
        blurred_glow = cv2.GaussianBlur(glow, (blur_size, blur_size), 0)
        beams_full = cv2.resize(beams, (width, height), interpolation=cv2.INTER_LINEAR)
        glow_full = cv2.resize(
            blurred_glow,
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )
        cv2.addWeighted(frame, 1.0, beams_full, 0.16, 0, frame)
        cv2.addWeighted(frame, 1.0, glow_full, 0.42, 0, frame)

        strobe_phase = (self.elapsed * 5.5) % 1.0
        if strobe_phase < 0.10:
            cv2.convertScaleAbs(frame, alpha=0.88, beta=18, dst=frame)

        display_fixture_y = max(8, int(height * 0.025))
        for index in range(fixture_count):
            anchor_x = int((index + 0.5) * width / fixture_count)
            color = self.COLORS[
                int(self.elapsed * 3.2 + index * 1.7) % len(self.COLORS)
            ]
            radius = max(5, width // 115)
            cv2.circle(frame, (anchor_x, display_fixture_y), radius + 4, color, 2, cv2.LINE_AA)
            cv2.circle(frame, (anchor_x, display_fixture_y), radius, (245, 245, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, (anchor_x, display_fixture_y), max(2, radius // 2), color, -1, cv2.LINE_AA)
