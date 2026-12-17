from matplotlib.backends.backend_qt import NavigationToolbar2QT
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from actpy.data import DataWrapper
from actpy.viz import HistoManager

# Largest value a QSpinBox can hold (C++ int)
MAX_SPIN = 2**31 - 1
# Font size of the whole window (buttons, selectors, tabs, status bar), relative to the default
FONT_SCALE = 1.25


class Plotter(QMainWindow):
    def __init__(self, wrap: DataWrapper) -> None:
        super().__init__()
        self.wrapper = wrap
        self.histman = HistoManager(wrap)

        # Window title
        self.setWindowTitle("ActPy plotter")

        # Update default font with a larget size
        font = self.font()
        font.setPointSizeF(font.pointSizeF() * FONT_SCALE)
        self.setFont(font)

        # Layout: navigation bar above the tabs
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addWidget(self._build_top_bar())
        layout.addWidget(self._build_tab_bar())
        self.setCentralWidget(central)

        self._connect_signals()
        self.refresh()

    # Construct widgets
    def _build_top_bar(self) -> QWidget:
        self.prev_button = QPushButton("Previous")
        self.prev_button.setShortcut("Left")
        self.next_button = QPushButton("Next")
        self.next_button.setShortcut("Right")
        self.exit_button = QPushButton("Exit")
        self.exit_button.setShortcut("q")

        # Run: a selection (combo) box
        self.run_box = QComboBox()
        self.run_box.addItems([str(run) for run in self.wrapper.it.runs])

        # Entry and event boxes (spin boxes)
        self.entry_box = QSpinBox()
        self.event_box = QSpinBox()
        self.event_box.setRange(0, MAX_SPIN)
        # Disable emitting signal while typing numbers
        for box in (self.entry_box, self.event_box):
            box.setKeyboardTracking(False)

        # Init top bar
        bar = QWidget()
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addStretch()  # dynamic spacer
        layout.addWidget(self.exit_button)
        layout.addSpacing(10)
        layout.addWidget(self.prev_button)
        layout.addSpacing(10)
        layout.addWidget(self.next_button)
        layout.addSpacing(20)
        for name, box in (
            ("Run", self.run_box),
            ("Entry", self.entry_box),
            ("Event", self.event_box),
        ):
            layout.addWidget(QLabel(name))
            layout.addWidget(box)
        layout.addStretch()
        return bar

    def _build_tab_bar(self) -> QTabWidget:
        tabs = QTabWidget()
        tabs.addTab(self._build_first_tab(), "Hist2D")
        return tabs

    def _build_first_tab(self) -> QWidget:
        # Create the MPL figure attached to this tab
        # No layout engine: fixed margins (set in HistoManager) so axes don't move between events
        # self.figure = Figure(layout="constrained")
        self.figure = Figure()
        # And the canvas that Qt uses to draw the figure above
        self.canvas = FigureCanvasQTAgg(self.figure)
        # And init the histo manager

        tab = QWidget()
        layout = QVBoxLayout(tab)
        # Add traditional matplotlib navigation bar
        toolbar = NavigationToolbar2QT(self.canvas, tab)
        toolbar.zoom()  # start by default in zoom mode as in root!
        layout.addWidget(toolbar)
        layout.addWidget(self.canvas)
        return tab

    def _connect_signals(self) -> None:
        self.prev_button.clicked.connect(self.go_previous)
        self.next_button.clicked.connect(self.go_next)
        self.exit_button.clicked.connect(self.close)
        self.run_box.currentIndexChanged.connect(self.on_run)
        self.entry_box.valueChanged.connect(self.on_entry)
        self.event_box.valueChanged.connect(self.on_event)

    # Actions or slots
    def go_next(self) -> None:
        self.wrapper.next()
        self.refresh()

    def go_previous(self) -> None:
        self.wrapper.previous()
        self.refresh()

    def on_run(self, index: int) -> None:
        self.wrapper.goto_entry(self.wrapper.it.runs[index], 0)
        self.refresh()

    def on_entry(self, entry: int) -> None:
        self.wrapper.goto_entry(self.wrapper.run, entry)
        self.refresh()

    def on_event(self, event: int) -> None:
        self.wrapper.goto_event(self.wrapper.run, event)
        self.refresh()

    # Fundamental method to update figures at any event listed above
    def refresh(self) -> None:
        self._update_selectors()
        self._draw()

    def _update_selectors(self) -> None:
        wrap = self.wrapper

        ## Update boxes for run, entry and event
        boxes = (self.run_box, self.entry_box, self.event_box)
        # However, block emitting signals otherwise the update will enter a loop of cally refresh itself
        for box in boxes:
            box.blockSignals(True)
        self.run_box.setCurrentIndex(wrap.it.run_idx)
        self.entry_box.setMaximum(wrap.it.run_entries[wrap.run][-1])
        self.entry_box.setValue(wrap.entry)
        self.event_box.setValue(wrap.event)
        for box in boxes:
            box.blockSignals(False)

        # Status bar
        self.statusBar().showMessage(
            f"run : {wrap.run}, entry : {wrap.entry} ({wrap.it.entry_idx + 1} of {len(wrap.it.run_entries[wrap.run])}), event {wrap.event}"
        )

        # Claude's suggestion : if limits reached, disable the buttons
        is_first = wrap.it.run_idx == 0 and wrap.entry == 0
        is_last = (
            wrap.it.run_idx == len(wrap.it.runs) - 1
            and wrap.it.entry_idx == len(wrap.it.run_entries[wrap.run]) - 1
        )
        self.prev_button.setEnabled(not is_first)
        self.next_button.setEnabled(not is_last)

    def _draw(self) -> None:
        self.figure.clear()
        # self._draw_toy()
        self.histman.draw(self.figure, 1)
        # Always draw the canvas. MPL doc recommends using draw_idle
        self.canvas.draw_idle()

    def _draw_toy(self) -> None:
        voxels = self.wrapper.voxels
        x, y = voxels["x"].to_numpy(), voxels["y"].to_numpy()
        axes = self.figure.subplots(2, 3)
        for ax, var in zip(axes.flat, ("time", "qtot", "ampl", "qwid", "satur")):
            ax.hist2d(
                x,
                y,
                bins=128,
                range=[[0, 128], [0, 128]],
                weights=voxels[var].to_numpy(),
                cmin=1e-9,
            )
            ax.set_title(var)
            ax.set_xlabel("x [pad]")
            ax.set_ylabel("y [pad]")
        axes.flat[5].set_axis_off()
