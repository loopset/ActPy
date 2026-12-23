import copy
import math

import hist
import polars as pl


class HistGrid:
    def __init__(self) -> None:
        self.grid: list[tuple[hist.Hist, tuple[str, ...]]] = []

    def add(self, h: hist.Hist, *cols: str) -> None:
        """Add a hist filled from cols, one per axis"""
        if len(cols) != h.ndim:
            raise ValueError(
                f"Hist with {h.ndim} axes needs {h.ndim} columns, got {cols}"
            )
        self.grid.append((h, cols))

    def fill(self, df: pl.DataFrame) -> None:
        """Fill every hist from its columns in df. Contents add up between calls"""
        for h, cols in self.grid:
            h.fill(*(df[c] for c in cols))

    def reset(self) -> None:
        """Empty every hist, keeping its axes"""
        for h, _ in self.grid:
            h.reset()

    def copy_reset(self) -> "HistGrid":
        """New grid with the same hists and columns, all empty. Hists are not shared"""
        new = copy.deepcopy(self)
        new.reset()
        return new

    def get_axes_grid(self) -> tuple[int, int]:
        """Return the figure axis grid for the present HistGrid"""
        n = len(self.grid)
        if n == 0:
            raise ValueError("Grid is empty")
        # Ceil to round always up
        return (math.ceil(n / 3), min(n, 3))  # rows, cols
