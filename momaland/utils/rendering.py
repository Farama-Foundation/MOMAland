"""Instance-owned pygame surfaces for human and RGB rendering."""

import pygame


class PygameRenderer:
    """Draw to an independent window or an off-screen surface."""

    def __init__(self, mode, size, title):
        """Initialize only the pygame subsystems required by this mode."""
        pygame.font.init()
        self.window = None
        self.fonts = {}
        if mode == "human":
            pygame.display.init()
            self.window = pygame.Window(title, size=size)
            self.surface = self.window.get_surface()
            self.clock = pygame.time.Clock()
        else:
            self.surface = pygame.Surface(size)

    def text(self, label, center, size, color):
        """Center a label using pygame's bundled font for consistent measurements."""
        if size not in self.fonts:
            self.fonts[size] = pygame.font.Font(None, size)
        image = self.fonts[size].render(str(label), True, color)
        self.surface.blit(image, image.get_rect(center=center))

    def present(self, fps):
        """Show a human frame or return an independent HWC array."""
        if self.window is None:
            return pygame.surfarray.array3d(self.surface).transpose(1, 0, 2)
        pygame.event.pump()
        self.window.flip()
        self.clock.tick(fps)

    def close(self):
        """Destroy only the window owned by this renderer."""
        if self.window is not None:
            self.window.destroy()
            self.window = None
