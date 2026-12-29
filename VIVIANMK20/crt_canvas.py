"""Resolution-independent drawing for the CRT.

Pages are laid out on a 540x360 grid and drawn straight at the tube's real
pixel size, so text stays sharp whatever border the picture is given. The
composite mode is 720x240, whose pixels are twice as tall as they are wide, so
x and y scale separately.
"""

from typing import Dict, Optional, Tuple

import pygame

WIDTH, HEIGHT = 540, 360

WHITE = (255, 255, 255)
GRAY = (195, 195, 195)
DARK = (80, 80, 80)
BLACK = (0, 0, 0)


class Canvas:
    def __init__(self, size: Tuple[int, int], font_path: str):
        self.surface = pygame.Surface(size)
        self._sx = size[0] / WIDTH
        self._sy = size[1] / HEIGHT
        self._font_path = font_path  # use a bold face: thin strokes blur away on so few lines
        self._fonts: Dict = {}

    def _font(self, size: float) -> pygame.font.Font:
        px = max(8, round(size * self._sx))
        if px not in self._fonts:
            try:
                self._fonts[px] = pygame.font.Font(self._font_path, px)
            except Exception:
                self._fonts[px] = pygame.font.Font(None, px)
        return self._fonts[px]

    def _x(self, x: float) -> int:
        return round(x * self._sx)

    def _y(self, y: float) -> int:
        return round(y * self._sy)

    def _stroke(self, width: float) -> int:
        return max(1, round(width * self._sy))

    def _squash(self, image: pygame.Surface) -> pygame.Surface:
        """Correct an image drawn with square pixels for the tube's tall ones."""
        ratio = self._sy / self._sx
        if abs(ratio - 1) < 0.02:
            return image
        return pygame.transform.smoothscale(
            image, (image.get_width(), max(1, round(image.get_height() * ratio))))

    def clear(self):
        self.surface.fill(BLACK)

    def text_width(self, text: str, size: float) -> float:
        return self._font(size).size(text)[0] / self._sx

    def text(self, text: str, size: float, x: float, y: float, align: str = 'left',
             color=WHITE, max_w: Optional[float] = None,
             min_size: Optional[float] = None) -> float:
        """Draw text with its line box starting at y. Returns the drawn width.

        With max_w, text shrinks down to min_size and is then cut with an ellipsis.
        """
        if max_w is not None:
            while size > (min_size or size) and self.text_width(text, size) > max_w:
                size -= 2
            if self.text_width(text, size) > max_w:
                while text and self.text_width(text + '…', size) > max_w:
                    text = text[:-1]
                text = text.rstrip() + '…'
        image = self._squash(self._font(size).render(text, True, color))
        px = self._x(x)
        if align == 'right':
            px -= image.get_width()
        elif align == 'center':
            px -= image.get_width() // 2
        self.surface.blit(image, (px, self._y(y)))
        return image.get_width() / self._sx

    def paragraph(self, text: str, y: float, height: float, sizes=(44, 36, 30, 26, 22),
                  color=WHITE):
        """Centred, word-wrapped text at the largest size that fits the height."""
        for size in sizes:
            lines, line = [], ''
            for word in text.split():
                trial = f'{line} {word}'.strip()
                if line and self.text_width(trial, size) > WIDTH - 32:
                    lines.append(line)
                    line = word
                else:
                    line = trial
            lines.append(line)
            step = size * 1.25
            if len(lines) * step <= height:
                break
        for i, line in enumerate(lines[:max(1, int(height // step))]):
            self.text(line, size, WIDTH / 2, y + i * step, 'center', color, max_w=WIDTH - 32)

    def rect(self, x, y, w, h, color=WHITE, outline: float = 0):
        if outline:
            for box in ((x, y, w, outline), (x, y + h - outline, w, outline),
                        (x, y, outline, h), (x + w - outline, y, outline, h)):
                self.rect(*box, color)
            return
        left, top = self._x(x), self._y(y)
        pygame.draw.rect(self.surface, color, (
            left, top, max(1, self._x(x + w) - left), max(1, self._y(y + h) - top)))

    def circle(self, x, y, r, color=WHITE, outline: float = 0):
        rx, ry = round(r * self._sx), round(r * self._sy)
        pygame.draw.ellipse(self.surface, color,
                            (self._x(x) - rx, self._y(y) - ry, rx * 2 + 1, ry * 2 + 1),
                            self._stroke(outline) if outline else 0)

    def image(self, image: pygame.Surface, x, y, w, h):
        size = (self._x(w), self._y(h))
        if image.get_size() != size:
            image = pygame.transform.smoothscale(image, size)
        self.surface.blit(image, (self._x(x), self._y(y)))

    def fit_square(self, load, size) -> Optional[pygame.Surface]:
        """Corrected version of a square image, where load(pixels) renders it."""
        image = load(max(1, self._x(size)))
        return image and self._squash(image)

    def center_image(self, image: pygame.Surface, y):
        self.surface.blit(image, ((self.surface.get_width() - image.get_width()) // 2, self._y(y)))
