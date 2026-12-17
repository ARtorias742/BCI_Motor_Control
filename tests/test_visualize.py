"""
Tests for CursorVisualizer.
"""

import os
import pytest

# Set headless mode before importing pygame
os.environ["SDL_VIDEODRIVER"] = "dummy"

import pygame
from src.visualize import CursorVisualizer


class TestCursorVisualizer:
    """Test CursorVisualizer functionality."""

    def setup_method(self):
        """Set up test fixtures."""
        pygame.init()
        self.visualizer = CursorVisualizer(headless=True)

    def teardown_method(self):
        """Clean up."""
        self.visualizer.quit()
        pygame.quit()

    def test_initial_position(self):
        """Cursor should start at center."""
        assert self.visualizer.cursor_pos == self.visualizer.screen_width // 2

    def test_update_left_moves_left(self):
        """Command 0 should move cursor left."""
        initial_pos = self.visualizer.cursor_pos
        self.visualizer.update(0)  # Left
        assert self.visualizer.cursor_pos < initial_pos

    def test_update_right_moves_right(self):
        """Command 1 should move cursor right."""
        initial_pos = self.visualizer.cursor_pos
        self.visualizer.update(1)  # Right
        assert self.visualizer.cursor_pos > initial_pos

    def test_bounds_left(self):
        """Cursor should not go past left edge."""
        # Move far left
        for _ in range(100):
            self.visualizer.update(0)
        assert self.visualizer.cursor_pos == 0

    def test_bounds_right(self):
        """Cursor should not go past right edge."""
        # Move far right
        for _ in range(100):
            self.visualizer.update(1)
        assert self.visualizer.cursor_pos == self.visualizer.screen_width - 20

    def test_quit_cleans_up(self):
        """quit() should not raise errors."""
        self.visualizer.quit()
        # Should be able to call quit multiple times
        self.visualizer.quit()