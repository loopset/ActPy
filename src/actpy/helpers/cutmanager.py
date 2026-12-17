from pathlib import Path
import json
import numpy as np
import matplotlib.path as mplpath
from matplotlib.axes import Axes
from matplotlib.widgets import PolygonSelector
import polars as pl


class CutManager:

    def __init__(self, cut_dir: str | Path) -> None:
        self.cut_dir = Path(cut_dir)
        self.cut_dir.mkdir(parents=True, exist_ok=True)  # ensure dir exists
        self.cuts: dict[str, dict] = {}
        # a dict per cut, storing {"points": [[xi, yi], ...]} graph points
        self._polygons: dict[str, mplpath.Path] = {}
        # polygons are the equivalent of TCutG in ROOT
        self._selectors: list[PolygonSelector] = []
        # mandatory to hold ref to selector otherwise mpl breaks

    def _path(self, file: str) -> Path:
        # Full path of a cut file, with the .json extension
        return self.cut_dir / Path(file).with_suffix(".json")

    def read(self, name: str, file: str) -> None:
        """Read a cut file and store it as name"""
        path = self._path(file)
        if not path.exists():
            raise FileNotFoundError(f"Cut file {path} does not exist")
        cut = json.loads(path.read_text())
        self.cuts[name] = cut
        self._polygons[name] = mplpath.Path(np.array(cut["points"]))

    def create(self, ax: Axes, file: str) -> None:
        """Draw a cut on ax and save it to file, also after each edit"""
        path = self._path(file)

        # Function to be executed when polygon is closed
        def onselect(points: list[tuple[float, float]]) -> None:
            # Store in file as json
            path.write_text(json.dumps({"points": points}, indent=2))
            # Message for safety
            print(f"Cut saved to {path}")

        self._selectors.append(PolygonSelector(ax, onselect, useblit=True, draw_bounding_box=True))  # type: ignore

    def plot(self, ax: Axes, which: str, **kwargs) -> None:
        """Plot the cut on ax"""
        points = self.cuts[which]["points"]
        closed = np.vstack([points, points[0]])  # close the polygon
        kwargs.setdefault("color", "crimson")
        kwargs.setdefault("ls", "--")
        ax.plot(closed[:, 0], closed[:, 1], **kwargs)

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
