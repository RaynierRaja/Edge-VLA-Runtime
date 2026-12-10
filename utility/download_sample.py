#!/usr/bin/env python3
"""Generate a deterministic sequential smart-camera RGB clip (.ppm)
for local C++20 frame-stream testing without external binary dependencies.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path


def generate_synthetic_clip(
    output_dir: Path,
    num_frames: int = 30,
    width: int = 224,
    height: int = 224,
) -> None:
    """Write sequential P6 PPM frames simulating a static room with a moving object."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(num_frames):
        # Static indoor wall/floor background + moving foreground subject; frame 20 flashes.
        is_spike = idx == 20
        box_x = 30 + (idx * 5) % (width - 60)
        box_y = height // 2 - 16

        buf = bytearray(width * height * 3)
        for y in range(height):
            for x in range(width):
                pos = (y * width + x) * 3
                if is_spike:
                    r, g, b = 235, 235, 240
                elif box_x <= x < box_x + 32 and box_y <= y < box_y + 32:
                    r, g, b = 210, 60, 40
                else:
                    wall = 180 if y < height // 2 else 65
                    shelf = 220 if (y > height // 2 and abs(x - width // 2) < 3) else wall
                    wave = int(8 * math.sin(x * 0.05))
                    r = max(0, min(255, shelf + wave))
                    g = max(0, min(255, shelf))
                    b = max(0, min(255, wall + 15))
                buf[pos] = r
                buf[pos + 1] = g
                buf[pos + 2] = b

        frame_path = output_dir / f"{idx:04d}.ppm"
        header = f"P6\n{width} {height}\n255\n".encode("ascii")
        frame_path.write_bytes(header + bytes(buf))


def main() -> None:
    parser = argparse.ArgumentParser(description="Create sample sequential PPM clip.")
    parser.add_argument("--out", type=Path, default=Path("data/sample_clip"))
    parser.add_argument("--frames", type=int, default=30)
    args = parser.parse_args()
    generate_synthetic_clip(args.out, num_frames=args.frames)
    print(f"Generated {args.frames} PPM frames in {args.out}")


if __name__ == "__main__":
    main()
