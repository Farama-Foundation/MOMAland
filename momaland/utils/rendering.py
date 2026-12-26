"""Instance-owned pygame surfaces for human and RGB rendering."""

import pygame


class PygameRenderer:
    """Draw to an independent window or an off-screen surface."""

    def __init__(self, mode, size, title):
        """Initialize only the pygame subsystems required by this mode."""
        pygame.font.init()
        self.window = None
        self.fonts = {}
        self._display = self._texture = None
        if mode == "human":
            pygame.display.init()
            if hasattr(pygame, "Window"):
                self.window = pygame.Window(title, size=size)
                self.surface = self.window.get_surface()
            else:
                # Some learning extras install classic pygame, which exposes independent
                # windows through SDL2 and needs a texture to display a software surface.
                from pygame._sdl2.video import Renderer, Texture, Window

                self.window = Window(title, size=size)
                self.surface = pygame.Surface(size)
                self._display = Renderer(self.window, accelerated=False)
                self._texture = Texture.from_surface(self._display, self.surface)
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
        if self._texture is None:
            self.window.flip()
        else:
            self._texture.update(self.surface)
            self._texture.draw()
            self._display.present()
        self.clock.tick(fps)

    def close(self):
        """Destroy only the window owned by this renderer."""
        if self.window is not None:
            self._texture = None
            self._display = None
            self.window.destroy()
            self.window = None
