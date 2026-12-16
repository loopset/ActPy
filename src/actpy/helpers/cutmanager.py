from pathlib import Path
import json
import numpy as np
import polars as pl
import matplotlib.path as mplpath
from matplotlib.axes import Axes
from matplotlib.widgets import PolygonSelector


class CutManager:

    def __init__(self, cut_dir: str | Path) -> None:
        self.cut_dir = Path(cut_dir)
        self.cut_dir.mkdir(parents=True, exist_ok=True)  # ensure dir exists
        self.cuts: dict[str, dict] = {}
        # a dict per cut, storing {"vars": [xvar, yvar] names} and {"points": [xi, yi] graph points}
        self._polygons: dict[str, mplpath.Path] = {}
        # polygons are the equivalent of TCutG in ROOT
        self._selectors: list[PolygonSelector] = []
        # mandatory to hold ref to selector otherwise mpl breaks

    def _add(self, name: str, cut: dict) -> None:
        self.cuts[name] = cut
        self._polygons[name] = mplpath.Path(np.array(cut["points"]))

    def read(self, name: str, file: str) -> None:
        if ".json" not in file:
            file += ".json"
        if not (self.cut_dir / file).exists():
            raise FileNotFoundError(f"Cut file {self.cut_dir / file} does not exist")
        cut = json.loads((self.cut_dir / file).read_text())
        self._add(name, cut)

    def create(self, ax: Axes, file: str, xvar: str = "x", yvar: str = "y") -> None:
        if ".json" not in file:
            file += ".json"

        # Function to be executed when polygon is closed
        def onselect(points: list[tuple[float, float]]) -> None:
            # Store in file as json
            (self.cut_dir / file).write_text(
                json.dumps({"vars": [xvar, yvar], "points": points}, indent=2)
            )
            # Message for safety
            print(f"Cut saved to {self.cut_dir / file}.json")

        self._selectors.append(PolygonSelector(ax, onselect, useblit=True, draw_bounding_box=True))  # type: ignore

    def plot(self, ax: Axes, which: str, **kwargs) -> None:
        points = self.cuts[which]["points"]
        closed = np.vstack([points, points[0]])  # close the polygon
        ax.plot(closed[:, 0], closed[:, 1], **kwargs)
