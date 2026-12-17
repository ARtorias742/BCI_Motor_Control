"""
Visualization module for BCI Motor Control.

Provides Pygame-based cursor visualization with headless mode support.
"""

import os
import sys
from typing import Optional

import pygame

from config import get_settings


class CursorVisualizer:
    """Pygame-based cursor visualization with headless mode support."""

    def __init__(self, headless: Optional[bool] = None):
        """
        Initialize cursor visualizer.

        Args:
            headless: If True, run without display. If None, uses config setting.
        """
        s = get_settings()
        self.screen_width = s.visualization.screen_width
        self.screen_height = s.visualization.screen_height
        self.cursor_speed = s.visualization.cursor_speed

        # Determine headless mode
        if headless is None:
            headless = s.headless or os.environ.get("SDL_VIDEODRIVER") == "dummy"

        self.headless = headless
        self.screen = None
        self.cursor_pos = self.screen_width // 2
        self.cursor = pygame.Rect(self.cursor_pos, self.screen_height // 2, 20, 20)

        if not headless:
            pygame.init()
            self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
            pygame.display.set_caption("BCI Motor Control")
        else:
            # Headless mode - initialize pygame without display
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            pygame.init()
            self.screen = pygame.Surface((self.screen_width, self.screen_height))

    def update(self, command: int) -> None:
        """
        Update cursor position based on command (0: left, 1: right).

        Args:
            command: 0 for left, 1 for right
        """
        if command == 0:  # Move left
            self.cursor_pos -= self.cursor_speed
        elif command == 1:  # Move right
            self.cursor_pos += self.cursor_speed

        # Keep cursor within screen bounds
        self.cursor_pos = max(0, min(self.cursor_pos, self.screen_width - 20))
        self.cursor.x = self.cursor_pos

        # Draw
        self.screen.fill((0, 0, 0))  # Black background
        pygame.draw.rect(self.screen, (255, 255, 255), self.cursor)  # White cursor

        if not self.headless:
            pygame.display.flip()

    def quit(self) -> None:
        """Clean up pygame resources."""
        pygame.quit()

    def handle_events(self) -> bool:
        """
        Handle pygame events.

        Returns:
            False if quit event received, True otherwise
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
        return True