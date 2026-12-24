from pathlib import Path
import json
import numpy as np
import matplotlib.path as mplpath
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.widgets import PolygonSelector
import matplotlib.pyplot as plt
import polars as pl
from collections.abc import Callable

from .histgrid import HistGrid


class CutManager:

    def __init__(self, cut_dir: str | Path) -> None:
        self.cut_dir = Path(cut_dir)
        self.cut_dir.mkdir(parents=True, exist_ok=True)  # ensure dir exists
        self.cuts: dict[str, dict] = {}
        # polygons are the equivalent of TCutG in ROOT
        self._polygons: dict[str, mplpath.Path] = {}
        # Store ref to dataframe
        self._df: pl.DataFrame | None = None
        # And to grid
        self._grid: HistGrid | None = None

        # Read dir
        self._read_dir()

    def set_df_grid(self, df: pl.DataFrame, grid: HistGrid) -> None:
        """Set the dataframe and grid to be used for auto plotting"""
        self._df = df
        self._grid = grid

    def _path(self, file: str) -> Path:
        # Full path of a cut file, with the .json extension. Not with_suffix: names may hold dots
        return self.cut_dir / f"{file.removesuffix('.json')}.json"

    def _read_dir(self):
        """Read all cut files in the cut directory"""
        for file in self.cut_dir.glob("*.json"):
            try:
                self.read(file.stem, file.name)
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Warning: skipping cut file {file}: {e!r}")

    def load_exprs(self) -> list[str]:
        """Read the common filter exprs from exprs.txt in the cut dir: one per line, # for comments"""
        path = self.cut_dir / "exprs.txt"
        if not path.exists():
            return []
        lines = [line.strip() for line in path.read_text().splitlines()]
        return [line for line in lines if line and not line.startswith("#")]

    def read(self, name: str, file: str) -> None:
        """Read a cut file and store it as name"""
        path = self._path(file)
        if not path.exists():
            raise FileNotFoundError(f"Cut file {path} does not exist")
        cut = json.loads(path.read_text())
        self.cuts[name] = cut
        self._polygons[name] = mplpath.Path(np.array(cut["points"]))

    def create(self, ax: Axes, x: str, y: str, file: str) -> None:
        """Draw a cut on ax and save it to file, also after each edit"""
        path = self._path(file)

        # Function to be executed when polygon is closed
        def onselect(points: list[tuple[float, float]]) -> None:
            # Store in file as json
            path.write_text(json.dumps({"cols": [x, y], "points": points}, indent=2))
            # Message for safety
            print(f"Cut on ({x}, {y}) saved to {path}")

        selector = PolygonSelector(ax, onselect, useblit=True, draw_bounding_box=True)  # type: ignore
        # Attach the selector to the axes, so it survives function scope (handled by pyplot)
        ax._cut_selector = selector  # type: ignore

    def ui(
        self,
        on_apply: Callable[[pl.Expr, str], tuple[int, int] | None] | None = None,
        figs: list[Figure] | None = None,
    ) -> None:
        """Open a small window to draw, create and apply cuts
        - on_apply(expr, label): what Apply does, returning (passed, total) events. None: apply_plot on the df and grid of set_df_grid
        - figs: figures whose axes are listed. None: the pyplot ones
        """
        from PySide6 import QtWidgets
        from .cutui import CutUI  # Qt only loaded when needed

        # Matplotlib creates the Qt app with the first figure: make it if there is none yet
        if QtWidgets.QApplication.instance() is None:
            QtWidgets.QApplication([])
        CutUI(self, on_apply=on_apply, figs=figs).show()

    def plot(self, ax: Axes, which: str, **kwargs) -> None:
        """Plot the cut on ax"""
        points = self.cuts[which]["points"]
        closed = np.vstack([points, points[0]])  # close the polygon
        kwargs.setdefault("color", "crimson")
        kwargs.setdefault("ls", "--")
        ax.plot(closed[:, 0], closed[:, 1], **kwargs)

    def _cols(self, which: str) -> tuple[str, str]:
        """Return the column names used by the cut"""
        if which not in self.cuts:
            raise KeyError(f"Cut {which} not loaded")
        if "cols" not in self.cuts[which]:
            raise KeyError(f"Cut {which} has no 'cols' in its file: create it again")
        x, y = self.cuts[which]["cols"]
        return x, y

    def make_expr(self, which: str) -> pl.Expr:
        """Return a polars expression that is True for points inside the cut"""
        x, y = self._cols(which)
        return self.is_inside(which, pl.col(x), pl.col(y))  # type: ignore

    def is_inside(self, which: str, x, y):
        """Check which (x, y) points are inside the cut. Works with floats, arrays, Series and pl.Expr"""
        if which not in self._polygons:
            raise KeyError(f"Cut {which} not loaded")

        # Polars: return expression to be evaluated in filter
        if isinstance(x, pl.Expr) or isinstance(y, pl.Expr):

            def is_inside_series(xy: pl.Series) -> pl.Series:
                return pl.Series(
                    self.is_inside(which, xy.struct.field("x"), xy.struct.field("y"))  # type: ignore
                )

            return (
                pl.struct(x=x, y=y)
                .map_batches(is_inside_series, return_dtype=pl.Boolean)
                .alias(which)
            )

        # Everything else
        xs = np.asarray(x, dtype=float)
        ys = np.asarray(y, dtype=float)
        points = np.column_stack([xs.ravel(), ys.ravel()])
        inside = self._polygons[which].contains_points(points).reshape(xs.shape)

        return bool(inside) if inside.ndim == 0 else inside

    def is_inside_df(self, which: str, df: pl.DataFrame) -> pl.DataFrame:
        """Filter a DataFrame to only include points inside the cut"""
        # Use col names defined in cut file
        x, y = self._cols(which)
        if x not in df.columns or y not in df.columns:
            raise KeyError(
                f"Cut {which} defined on ({x}, {y}), but df has columns {df.columns}"
            )

        return df.filter(self.make_expr(which))

    def apply_plot(
        self,
        which: str | pl.Expr,
        df: pl.DataFrame,
        grid: HistGrid,
        fig: Figure | None = None,
        **kwargs,
    ) -> pl.DataFrame:
        """Plot grid with all of df in grey and the events passing which on top. Return those events
        - which: a cut name or a polars expr
        """
        # Fill the original grid
        # Copy it, as the argument serves only as a template
        back = grid.copy_reset()
        back.fill(df)

        # Apply the cut
        if isinstance(which, str):
            df_filtered = self.is_inside_df(which, df)
        else:
            df_filtered = df.filter(which)

        # And copy the grid again, now with the cut applied
        front = grid.copy_reset()
        front.fill(df_filtered)

        # Plot!
        if fig is None:
            fig = plt.figure(figsize=(12, 8))
        # Default arguments
        kwargs.setdefault("cmin", 1)
        kwargs.setdefault("cbar", False)

        # squeeze=False: always a 2D array, also for a single panel
        axs = fig.subplots(*grid.get_axes_grid(), squeeze=False).flatten()
        for ax, (hback, _), (hfront, _) in zip(axs, back.grid, front.grid):
            # 1D: kwargs (cmin, cbar, ...) only exist for 2D
            if hback.ndim == 1:
                hback.plot(ax=ax, histtype="fill", color="lightgrey")
                hfront.plot(ax=ax)
            # 2D: background in grey, foreground on top
            else:
                hback.plot(ax=ax, cmap="Greys_r", **kwargs)
                hfront.plot(ax=ax, alpha=0.75, **kwargs)

        fig.suptitle(
            f"Cut {which} applied" if isinstance(which, str) else "Filter applied"
        )

        return df_filtered
