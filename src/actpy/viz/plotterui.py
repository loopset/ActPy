from matplotlib.backend_bases import key_press_handler
from matplotlib.backends.backend_qt import NavigationToolbar2QT
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from collections.abc import Callable

import polars as pl

from actpy.data import DataWrapper
from actpy.helpers import CutManager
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
        # Cuts, if their folder is set in plotter.toml
        self.cutman = CutManager(painter.cut_dir) if painter.cut_dir else None
        # Store figures and canvases
        self.figures: list[Figure] = []
        self.canvases: list[FigureCanvasQTAgg] = []

        # Window title
        self.setWindowTitle("ActPy plotter")

        # Update default font with a larger size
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

        # Cuts: open the cut window, clear the filter, and show the one in use
        self.cuts_button = QPushButton("Cuts")
        self.clear_button = QPushButton("Clear")
        self.filter_text = QLineEdit(readOnly=True, placeholderText="No cuts applied")
        self.filter_text.setFixedWidth(250)
        if self.cutman is None:
            for widget in (self.cuts_button, self.clear_button, self.filter_text):
                widget.setEnabled(False)
            self.filter_text.setPlaceholderText("Cuts disabled: no cuts in plotter.toml")

        # Run: a selection (combo) box
        self.run_box = QComboBox()
        self.run_box.addItems([str(run) for run in self.wrapper.runs])

        # Entry and event boxes (spin boxes)
        self.entry_box = QSpinBox()
        self.event_box = QSpinBox()
        # Wide ranges: a value not in the selection is refused by the wrapper
        for box in (self.entry_box, self.event_box):
            box.setRange(0, MAX_SPIN)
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
        # Right: cut buttons, the filter in use below them
        cuts = QGridLayout()
        cuts.addWidget(self.cuts_button, 0, 0)
        cuts.addWidget(self.clear_button, 0, 1)
        cuts.addWidget(self.filter_text, 1, 0, 1, 2)  # row 1, spans 2 columns
        layout.addLayout(cuts)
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
        # Added support for the default mpl keybindings (g grid, l log, h home, s save...):
        # only pyplot windows connect them, so connect them here and let a click focus the canvas
        canv.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        canv.mpl_connect("key_press_event", lambda event: key_press_handler(event, canv, toolbar))
        layout.addWidget(toolbar)
        layout.addWidget(canv)
        return tab

    def _connect_signals(self) -> None:
        self.prev_button.clicked.connect(self.go_previous)
        self.next_button.clicked.connect(self.go_next)
        self.exit_button.clicked.connect(self.close)
        self.cuts_button.clicked.connect(self.open_cuts)
        self.clear_button.clicked.connect(lambda: self.apply_filter(None, ""))
        self.run_box.currentIndexChanged.connect(self.on_run)
        self.entry_box.valueChanged.connect(self.on_entry)
        self.event_box.valueChanged.connect(self.on_event)
        # Double click a tab to open it in its own window
        self.tabs.tabBarDoubleClicked.connect(self.detach)
        # Ctrl+Tab / Ctrl+Shift+Tab: next / previous tab, wherever the focus is
        QShortcut(QKeySequence("Ctrl+Tab"), self, lambda: self._switch_tab(1))
        QShortcut(QKeySequence("Ctrl+Shift+Tab"), self, lambda: self._switch_tab(-1))

    # Actions or slots
    def _switch_tab(self, step: int) -> None:
        """Go step tabs forward, wrapping around"""
        self.tabs.setCurrentIndex((self.tabs.currentIndex() + step) % self.tabs.count())

    def go_next(self) -> None:
        self.wrapper.next()
        self.refresh()

    def go_previous(self) -> None:
        self.wrapper.previous()
        self.refresh()

    def on_run(self, index: int) -> None:
        self.wrapper.goto_run(self.wrapper.runs[index])
        self.refresh()

    def on_entry(self, entry: int) -> None:
        self.wrapper.goto_entry(self.wrapper.run, entry)
        self.refresh()

    def on_event(self, event: int) -> None:
        self.wrapper.goto_event(self.wrapper.run, event)
        self.refresh()

    def open_cuts(self) -> None:
        """Open the cut window on the plotter figures: its Apply filters the events"""
        if self.cutman is not None:
            self.cutman.ui(on_apply=self.apply_filter, figs=self.figures)

    def apply_filter(self, expr: pl.Expr | None, label: str) -> tuple[int, int] | None:
        """Browse only the events passing expr, all if None. Return (passed, total) events"""
        if not self.wrapper.apply_filter(expr):
            QMessageBox.warning(self, "ActPy plotter", f"{label}: no events pass")
            return None
        self.filter_text.setText(label)
        # Runs of the filtered events, without triggering on_run
        self.run_box.blockSignals(True)
        self.run_box.clear()
        self.run_box.addItems([str(run) for run in self.wrapper.runs])
        self.run_box.blockSignals(False)
        # Grid tabs are rebuilt from the filtered events at the next draw
        for fig in self.figures[1:]:
            fig.clear()
        self.refresh()
        return len(self.wrapper), len(self.wrapper._df_all)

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
        # Closing the main window closes all the others: detached tabs, cut windows...
        QApplication.closeAllWindows()
        super().closeEvent(event)

    # Fundamental method to update figures at any event listed above
    def refresh(self) -> None:
        self._update_selectors()
        self._draw()

    def _update_selectors(self) -> None:
        wrap = self.wrapper

        ## Update boxes for run, entry and event
        boxes = (self.run_box, self.entry_box, self.event_box)
        # However, block emitting signals otherwise the update will enter a loop of calls to refresh itself
        for box in boxes:
            box.blockSignals(True)
        self.run_box.setCurrentIndex(wrap.runs.index(wrap.run))
        self.entry_box.setValue(wrap.entry)
        self.event_box.setValue(wrap.event)
        for box in boxes:
            box.blockSignals(False)

        # Status bar
        self.statusBar().showMessage(
            f"run : {wrap.run}, entry : {wrap.entry}, event {wrap.event} ({wrap.index + 1} of {len(wrap)})"
        )

        # Disable the buttons at the ends of the selection
        self.prev_button.setEnabled(wrap.index > 0)
        self.next_button.setEnabled(wrap.index < len(wrap) - 1)

    def _draw(self) -> None:
        # Every tab, detached or not
        for i, (fig, canv) in enumerate(zip(self.figures, self.canvases)):
            self.painter.draw(fig, i + 1)
            canv.draw_idle()  # IDLE is recommended by MPL documentation
