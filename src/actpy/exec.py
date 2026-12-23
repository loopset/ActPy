import argparse
import sys


def plotter(argv: list[str] | None = None):
    # Load matplotlib style
    import matplotlib.style as mplstyle

    mplstyle.use("actpy.viz.actpy")

    parser = argparse.ArgumentParser(description="ActPy plotter")
    parser.add_argument(
        "config", help="data config: TOML file or dir holding data.toml"
    )
    args = parser.parse_args(argv)

    from PySide6.QtWidgets import QApplication
    from actpy.data import DataManager, DataWrapper
    from actpy.viz import PlotterUI, PlotterPainter

    # Datamanager
    dataman = DataManager(args.config)
    # Painter
    painter = PlotterPainter(args.config)
    # Request plot modes to data
    dataman.request_modes(painter.modes)
    # And initialize wrapper
    datawrapper = DataWrapper(dataman)
    painter.set_wrapper(datawrapper)

    app = QApplication(sys.argv)
    window = PlotterUI(datawrapper, painter)
    window.showMaximized()

    return app.exec()
