"""Handle mouse input and convert to game actions"""

import pygame


class InputHandler:
    """Converts mouse events to column selections for Connect 4"""

    CELL_SIZE = 100
    HEADER_HEIGHT = 100

    def __init__(self, renderer):
        """
        Initialize input handler

        Args:
            renderer: Connect4Renderer instance
        """
        self.renderer = renderer

    def get_column_from_mouse(self, mouse_pos):
        """
        Convert mouse coordinates to column index

        Args:
            mouse_pos: Tuple of (x, y) mouse coordinates

        Returns:
            Column index (0-6) if valid, None otherwise
        """
        x, y = mouse_pos

        # Check if click is within board area (not header)
        if y < self.HEADER_HEIGHT:
            return None

        # Calculate column (0-6)
        col = x // self.CELL_SIZE

        if 0 <= col < 7:
            return col
        return None

    def get_hovered_column(self):
        """
        Get column currently under mouse (for hover effect)

        Returns:
            Column index (0-6) if hovering over board, None otherwise
        """
        mouse_pos = pygame.mouse.get_pos()
        return self.get_column_from_mouse(mouse_pos)

    def handle_events(self):
        """
        Process Pygame events

        Returns:
            Tuple of (event_type, data):
            - ('click', col): Mouse clicked on column col
            - ('quit', None): Window close requested
            - (None, None): No significant event
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return ('quit', None)

            if event.type == pygame.MOUSEBUTTONDOWN:
                col = self.get_column_from_mouse(event.pos)
                if col is not None:
                    return ('click', col)

        return (None, None)
