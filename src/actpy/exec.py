import argparse
import sys


def plotter(argv: list[str] | None = None):
    # Load matplotlib style
    import matplotlib.style as mplstyle
    mplstyle.use("actpy.viz.actpy")

    parser = argparse.ArgumentParser(description="ActPy plotter")
    parser.add_argument("data_dir", help="dir where preprocessed data are located")
    args = parser.parse_args(argv)

    from PySide6.QtWidgets import QApplication
    from actpy.data import DataManager, DataWrapper
    from actpy.viz import Plotter

    dataman = DataManager(args.data_dir)
    datawrapper = DataWrapper(dataman)

    app = QApplication(sys.argv)
    window = Plotter(datawrapper)
    window.showMaximized()

    return app.exec()
