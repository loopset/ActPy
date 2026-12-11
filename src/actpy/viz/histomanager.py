from actpy.data import DataWrapper
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import numpy as np
import hist


class HistoManager:
    """A class that mediates between DataWrapper and Plotter to display the data"""

    def __init__(self, wrapper: DataWrapper) -> None:
        self.wrapper = wrapper

    def draw(self, fig: Figure, idx: int) -> None:
        match idx:
            case 1:
                self.draw_first(fig)
            case _:
                raise ValueError("HistManager.draw() undefined draw for this tabindex")
        return

    def draw_first(self, fig: Figure) -> None:
        axs = fig.subplot_mosaic(
            [["3d", "ampl", "time"], ["qtot", "qwid", "satur"]],
            per_subplot_kw={"3d": {"projection": "3d"}},  # make first plot the 3d view
        )
        # Data
        data = self.wrapper.hits
        x = data["x"].to_numpy()
        y = data["y"].to_numpy()
        time = data["time"].to_numpy()
        ampl = data["ampl"].to_numpy()

        # Define limits
        xlims, ylims, tlims = (0, 128), (0, 128), (0, 512)

        # And now plot in each subplot!
        # [0,0]
        ax = axs["3d"]
        ax.scatter(x, y, time, c=ampl, cmap="managua_r")
        # Set limits
        ax.set_xlim(xlims)
        ax.set_ylim(ylims)
        ax.set_zlim(tlims)  # type: ignore

        # [0,1] -> Traditional pad view
        ax = axs["ampl"]
        h = (
            hist.Hist.new.Reg(128, 0, 128, label="X")
            .Reg(128, 0, 128, label="Y")
            .Double()
        )
        h.fill(x, y, weight=ampl)
        self._draw_hist2d(fig, ax, h)
        # h.plot(ax=ax, cmap="managua_r", cmin=1, cbar=False)

        return

    def _draw_hist2d(self, fig: Figure, ax: Axes, h: hist.Hist) -> None:
        values = h.values()
        # Ignore empy bins
        values = np.where(values != 0, values, np.nan)
        mesh = ax.pcolormesh(
            h.axes[0].edges, h.axes[1].edges, values.T, cmap="managua_r"
        )
        fig.colorbar(mesh, ax=ax)
