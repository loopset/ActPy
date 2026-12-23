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

from collections.abc import Callable

from actpy.data import DataWrapper
from actpy.viz import PlotterPainter

# Largest value a QSpinBox can hold (C++ int)
MAX_SPIN = 2**31 - 1
# Font size of the whole window (buttons, selectors, tabs, status bar), relative to the default
FONT_SCALE = 1.25


class TabWindow(QMainWindow):
    """A detached tab as a normal window. Closing it gives the tab back"""

    def __init__(self, page: QWidget, title: str, on_close: Callable) -> None:
        super().__init__()
        self.on_close = on_close
        self.setWindowTitle(title)
        self.setCentralWidget(page)
        page.show()

    def closeEvent(self, event) -> None:
        self.on_close(self, self.takeCentralWidget())
        super().closeEvent(event)


class PlotterUI(QMainWindow):
    def __init__(self, wrap: DataWrapper, painter: PlotterPainter) -> None:
        super().__init__()
        self.wrapper = wrap
        self.painter = painter
        # Store figures and canvases
        self.figures: list[Figure] = []
        self.canvases: list[FigureCanvasQTAgg] = []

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
        # First tab: no layout engine, fixed margins (set in PlotterPainter) so axes don't move between events
        # Grid tabs: hists are drawn once, so constrained layout does not move the axes between events
        figures = [("Basic", Figure())] + [
            (f"Grid {i}", Figure(layout="constrained"))
            for i in range(len(self.painter.grids))
        ]
        # Original order and titles, to put detached tabs back in place
        self.pages = [self._build_tab(fig) for _, fig in figures]
        self.titles = [title for title, _ in figures]
        self.tabs = QTabWidget()
        for page, title in zip(self.pages, self.titles):
            self.tabs.addTab(page, title)
        self.windows: list[TabWindow] = []
        return self.tabs

    def _build_tab(self, fig: Figure) -> QWidget:
        self.figures.append(fig)
        # And the canvas that Qt uses to draw the figure
        canv = FigureCanvasQTAgg(fig)
        self.canvases.append(canv)

        tab = QWidget()
        layout = QVBoxLayout(tab)
        # Add traditional matplotlib navigation bar
        toolbar = NavigationToolbar2QT(canv, tab)
        toolbar.zoom()  # start by default in zoom mode as in root!
        layout.addWidget(toolbar)
        layout.addWidget(canv)
        return tab

    def _connect_signals(self) -> None:
        self.prev_button.clicked.connect(self.go_previous)
        self.next_button.clicked.connect(self.go_next)
        self.exit_button.clicked.connect(self.close)
        self.run_box.currentIndexChanged.connect(self.on_run)
        self.entry_box.valueChanged.connect(self.on_entry)
        self.event_box.valueChanged.connect(self.on_event)
        # Double click a tab to open it in its own window
        self.tabs.tabBarDoubleClicked.connect(self.detach)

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

    def detach(self, index: int) -> None:
        """Move tab index to its own window"""
        page, title = self.tabs.widget(index), self.tabs.tabText(index)
        if page is None:  # double click outside the tabs
            return
        self.tabs.removeTab(index)
        window = TabWindow(page, title, self.attach)
        window.resize(self.tabs.size())
        window.show()
        self.windows.append(window)

    def attach(self, window: TabWindow, page: QWidget) -> None:
        """Put a detached tab back, at its original position"""
        self.windows.remove(window)
        k = self.pages.index(page)
        # Its index: how many tabs before it are in the tab bar
        index = sum(self.tabs.indexOf(p) != -1 for p in self.pages[:k])
        self.tabs.insertTab(index, page, self.titles[k])

    def closeEvent(self, event) -> None:
        # Closing the main window closes the detached ones too
        for window in list(self.windows):
            window.close()
        super().closeEvent(event)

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
        # Every tab, detached or not
        for i, (fig, canv) in enumerate(zip(self.figures, self.canvases)):
            self.painter.draw(fig, i + 1)
            canv.draw_idle()  # IDLE is recommended by MPL documentation
