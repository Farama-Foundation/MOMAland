"""Load Gymnasium's Frozen Lake sprites for Item Gathering."""

from pathlib import Path

import pygame


ASSETS = Path(__file__).with_name("assets")


def colored_sprites(filename, base_color, count):
    """Vary only the elf's clothing or gift wrapping, keeping the first sprite unchanged."""
    original = pygame.image.load(ASSETS / filename)
    sprites = [original]
    for i in range(1, count):
        # Space successive hues by the golden angle so adding types preserves earlier colors.
        color = pygame.Color(0)
        color.hsva = ((225 - (i - 1) * 137.508) % 360, 66, 83, 100)
        sprite = original.copy()
        with pygame.PixelArray(sprite) as pixels:
            pixels.replace(base_color, color)
        sprites.append(sprite)
    return sprites
