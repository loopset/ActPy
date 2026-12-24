import argparse
import sys


def plotter(argv: list[str] | None = None):
    # Load matplotlib style
    import matplotlib.style as mplstyle

    mplstyle.use("actpy.viz.actpy")

    parser = argparse.ArgumentParser(description="ActPy plotter")
    parser.add_argument(
        "data",
        nargs="?",
        default=None,
        help="configs dir holding data.toml and plotter.toml. Default: configs/ found from the current dir upwards",
    )
    args = parser.parse_args(argv)

    from PySide6.QtWidgets import QApplication
    from actpy.data import DataManager, DataWrapper
    from actpy.viz import PlotterUI, PlotterPainter

    # Datamanager
    dataman = DataManager(args.data)
    # Painter
    painter = PlotterPainter(args.data)
    # Request plot modes to data
    dataman.request_modes(painter.modes)
    # And initialize wrapper
    datawrapper = DataWrapper(dataman)
    painter.set_wrapper(datawrapper)

    app = QApplication(sys.argv)
    window = PlotterUI(datawrapper, painter)
    window.showMaximized()

    return app.exec()
