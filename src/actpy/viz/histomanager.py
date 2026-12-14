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
            # Fixed margins and spacing (figure fractions): colorbar labels can't shift the axes
            gridspec_kw={
                "left": 0.05,
                "right": 0.975,
                "bottom": 0.075,
                "top": 0.975,
                "wspace": 0.15,
                "hspace": 0.25,
            },
        )
        # Data
        data = self.wrapper.voxels
        x = data["x"].to_numpy()
        y = data["y"].to_numpy()
        time = data["time"].to_numpy()
        ampl = data["ampl"].to_numpy()

        # Define limits
        xlims, ylims, tlims = (0, 128), (0, 128), (0, 12)

        # And now plot in each subplot!
        # [0,0]
        ax = axs["3d"]
        # Trick to disable default zoom mode only for 3d
        ax.set_navigate(False)
        ax.get_navigate_mode = lambda: None
        ax.set_box_aspect(None, zoom=1.05) # type: ignore

        ax.scatter(x, y, time, c=ampl, cmap="managua_r")
        # Set limits
        ax.set_xlim(xlims)
        ax.set_ylim(ylims)
        ax.set_zlim(tlims)  # type: ignore
        ax.set_xlabel("X [pad]")
        ax.set_ylabel("Y [pad]")
        ax.set_zlabel(r"Time [$\mu$s]")  # type: ignore

        # [0,1] -> Traditional pad view
        ax = axs["ampl"]
        h = (
            hist.Hist.new.Reg(128, 0, 128, label="X")
            .Reg(128, 0, 128, label="Y")
            .Double()
        )
        h.fill(x, y, weight=ampl)
        self._draw_hist2d(fig, ax, h)
        ax.set_xlabel("X [pad]")
        ax.set_ylabel("Y [pad]")
        ax.set_title("Amp")

        # [0,2] -> time
        ax = axs["time"]
        h = (
            hist.Hist.new.Reg(128, 0, 128, label="X")
            .Reg(128, 0, 128, label="Y")
            .Double()
        )
        h.fill(x, y, weight=time)
        self._draw_hist2d(fig, ax, h, vmin=0, vmax=15)
        ax.set_xlabel("X [pad]")
        ax.set_ylabel("Y [pad]")
        ax.set_title(r"Time [$\mu$s]")

        # [1,0] -> qtot
        ax = axs["qtot"]
        h = (
            hist.Hist.new.Reg(128, 0, 128, label="X")
            .Reg(128, 0, 128, label="Y")
            .Double()
        )
        h.fill(x, y, weight=data["qtot"].to_numpy())
        self._draw_hist2d(fig, ax, h)
        ax.set_xlabel("X [pad]")
        ax.set_ylabel("Y [pad]")
        ax.set_title("Qtot")

        # [1,1] -> qwid
        ax = axs["qwid"]
        h = (
            hist.Hist.new.Reg(128, 0, 128, label="X")
            .Reg(128, 0, 128, label="Y")
            .Double()
        )
        h.fill(x, y, weight=data["qwid"].to_numpy())
        self._draw_hist2d(fig, ax, h)
        ax.set_xlabel("X [pad]")
        ax.set_ylabel("Y [pad]")
        ax.set_title("Qwid")

        # [1,2] -> satur
        ax = axs["satur"]
        h = (
            hist.Hist.new.Reg(128, 0, 128, label="X")
            .Reg(128, 0, 128, label="Y")
            .Double()
        )
        h.fill(x, y, weight=data["satur"].to_numpy())
        self._draw_hist2d(fig, ax, h)
        ax.set_xlabel("X [pad]")
        ax.set_ylabel("Y [pad]")
        ax.set_title("Satur")

        return

    def _draw_hist2d(self, fig: Figure, ax: Axes, h: hist.Hist, **kwargs) -> None:
        values = h.values()
        # Ignore empy bins
        values = np.where(values != 0, values, np.nan)
        mesh = ax.pcolormesh(
            h.axes[0].edges, h.axes[1].edges, values.T, cmap="managua_r", **kwargs
        )
        fig.colorbar(mesh, ax=ax, pad=0.005)
