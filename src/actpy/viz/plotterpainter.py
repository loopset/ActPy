from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.collections import PathCollection, QuadMesh
from matplotlib.image import AxesImage
import numpy as np
import hist
from pathlib import Path
from actpy.data import DataMode, DataWrapper
import tomllib
import importlib.util
from types import ModuleType
from actpy.helpers import HistGrid
from actpy.utils import find_config_dir

# Pad plane maps of the first tab: {voxel column: title}
PAD_MAPS = {
    "ampl": "Amp",
    "time": r"Time [$\mu$s]",
    "qtot": "Qtot",
    "qwid": "Qwid",
    "satur": "Satur",
}


class PlotterPainter:
    """A class that mediates between DataWrapper and PlotterUI to display the data"""

    # Set later: by set_wrapper, and by the first draw_first
    wrapper: DataWrapper
    ax3d: Axes

    def __init__(self, config_dir: str | Path | None = None) -> None:
        # Per grid: the current event marker of each axes, with its columns
        self.markers: dict[int, list[tuple[Line2D, tuple[str, ...]]]] = {}
        # First tab: one pad plane hist reused for every map, and the artists to update
        self.pad = hist.Hist.new.Reg(128, 0, 128).Reg(128, 0, 128).Double()
        self.meshes: dict[str, QuadMesh] = {}
        self.pad_axes: list[Axes] = []
        self.scatter: PathCollection | None = None
        self.read_config(config_dir if config_dir is not None else find_config_dir())

    def read_config(self, config_path: str | Path) -> None:
        """Read plotter.toml: modes, grids and cuts. Relative paths are relative to its folder"""
        config_path = Path(config_path)
        if config_path.is_dir():
            config_path /= "plotter.toml"
        with open(config_path, "rb") as f:
            config = tomllib.load(f)
        # Joining an absolute path keeps it as is
        folder = config_path.parent
        # Modes required for this plotter
        self.modes = [DataMode(mode) for mode in config.get("modes", [])]
        # Grids
        self.grids = self.load_grids(
            [(name, folder / file) for name, file in config.get("grids", [])]
        )
        # Folder of the cut files, optional
        self.cut_dir = folder / config["cuts"] if "cuts" in config else None

    def load_grids(self, pairs: list[tuple[str, Path]]) -> list[HistGrid]:
        """Load the HistGrid of each (name, file) pair, in order"""
        # Each file is run only once, even if it holds several grids
        modules: dict[Path, ModuleType] = {}
        grids = []
        for name, file in pairs:
            if file not in modules:
                spec = importlib.util.spec_from_file_location(Path(file).stem, file)
                if spec is None or spec.loader is None:
                    raise ImportError(f"Could not load spec from {file}")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                modules[file] = module
            grid = getattr(modules[file], name, None)
            if not isinstance(grid, HistGrid):
                raise TypeError(f"No HistGrid called {name} in {file}")
            grids.append(grid)
        return grids

    def set_wrapper(self, wrapper: DataWrapper) -> None:
        self.wrapper = wrapper

    def draw(self, fig: Figure, idx: int) -> None:
        match idx:
            case 1:
                self.draw_first(fig)
            case _ if 0 <= idx - 2 < len(self.grids):
                self.draw_grid(fig, idx - 2)
            case _:
                print(
                    f"Warning: PlotterPainter.draw() undefined draw for this tabindex: {idx}"
                )

    def draw_first(self, fig: Figure) -> None:
        """Current event: 3d view and pad plane maps. Axes are built once, then updated"""
        # First call: build axes, colorbars and labels
        if not fig.axes:
            axs = fig.subplot_mosaic(
                [["3d", "ampl", "time"], ["qtot", "qwid", "satur"]],
                per_subplot_kw={
                    "3d": {"projection": "3d"}
                },  # make first plot the 3d view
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
            ax = axs["3d"]
            # Trick to disable default zoom mode only for 3d
            ax.set_navigate(False)
            ax.get_navigate_mode = lambda: None
            ax.set_box_aspect(None, zoom=1.05)  # type: ignore
            ax.set(xlim=(0, 128), ylim=(0, 128), zlim=(0, 12))
            ax.set(xlabel="X [pad]", ylabel="Y [pad]", zlabel=r"Time [$\mu$s]")
            self.ax3d = ax
            # Pad plane maps, drawn empty: data comes below
            for name, title in PAD_MAPS.items():
                ax = axs[name]
                # Time has a fixed range
                kwargs = {"vmin": 0, "vmax": 15} if name == "time" else {}
                self.meshes[name] = self._draw_hist2d(fig, ax, self.pad, **kwargs)
                self.pad_axes.append(ax)
                ax.set(xlabel="X [pad]", ylabel="Y [pad]", title=title)

        # Every call: draw the current event
        voxels = self.wrapper.voxels
        x, y = voxels["x"].to_numpy(), voxels["y"].to_numpy()
        # 3d scatter is replaced: updating it in place needs private attributes
        if self.scatter is not None:
            self.scatter.remove()
        self.scatter = self.ax3d.scatter(
            x,
            y,
            voxels["time"].to_numpy(),
            c=voxels["ampl"].to_numpy(),
            cmap="managua_r",
        )
        # Pad maps: refill the hist and swap the mesh values
        # Undo any zoom from the previous event
        xlim, ylim = (axis.edges[[0, -1]] for axis in self.pad.axes)
        for ax in self.pad_axes:
            ax.set(xlim=xlim, ylim=ylim)
        for name, mesh in self.meshes.items():
            self.pad.reset()
            self.pad.fill(x, y, weight=voxels[name].to_numpy())
            values = self._values(self.pad)
            mesh.set_array(values.T)
            if name == "time":
                continue
            # New color range for this event, [0, 1] if empty
            mesh.autoscale()
            if np.isnan(values).all():
                mesh.set_clim(0, 1)

    def draw_grid(self, fig: Figure, i: int) -> None:
        """Hists of grid i with the filtered events, drawn once, and a marker on the current event"""
        # First call: fill with the filtered events, plot, and add one marker per axes
        if not fig.axes:
            grid = self.grids[i].copy_reset()
            grid.fill(self.wrapper._df_filter)
            self.markers[i] = []
            axs = fig.subplots(*grid.get_axes_grid(), squeeze=False).flatten()
            for ax, (h, cols) in zip(axs, grid.grid):
                if h.ndim == 1:
                    h.plot(ax=ax)
                    marker = ax.axvline(np.nan, color="red")
                else:
                    # Log scale needs entries: a filter can leave a hist empty
                    self._draw_hist2d_imshow(
                        fig, ax, h, norm="log" if h.sum() > 0 else None
                    )
                    ax.set(xlabel=h.axes[0].label, ylabel=h.axes[1].label)
                    marker = ax.plot([], [], "*", color="red", ms=12)[0]
                self.markers[i].append((marker, cols))
            for ax in axs[len(grid.grid) :]:
                ax.set_visible(False)
        # Every call: move the markers to the current event
        row = self.wrapper.row
        for marker, cols in self.markers[i]:
            if len(cols) == 1:
                marker.set_xdata([row[cols[0]]] * 2)
            else:
                marker.set_data([row[cols[0]]], [row[cols[1]]])

    def _values(self, h: hist.Hist) -> np.ndarray:
        # Empty bins as NaN, so they are not drawn
        values = h.values()
        return np.where(values != 0, values, np.nan)

    def _draw_hist2d(self, fig: Figure, ax: Axes, h: hist.Hist, **kwargs) -> QuadMesh:
        mesh = ax.pcolormesh(
            h.axes[0].edges,
            h.axes[1].edges,
            self._values(h).T,
            cmap="managua_r",
            rasterized=True,
            **kwargs,
        )
        fig.colorbar(mesh, ax=ax, pad=0.005)
        return mesh

    def _draw_hist2d_imshow(
        self, fig: Figure, ax: Axes, h: hist.Hist, **kwargs
    ) -> AxesImage:
        """Draw a 2D hist as an image: faster than pcolormesh, only for regular binning"""
        xedges, yedges = h.axes[0].edges, h.axes[1].edges
        image = ax.imshow(
            self._values(h).T,
            origin="lower",  # first row at the bottom, as pcolormesh
            extent=(
                xedges[0],
                xedges[-1],
                yedges[0],
                yedges[-1],
            ),  # each cell spans its bin
            aspect="auto",  # fill the axes, not square cells
            interpolation="nearest",  # no smoothing between bins
            cmap="managua_r",
            **kwargs,
        )
        fig.colorbar(image, ax=ax, pad=0.005)
        return image
