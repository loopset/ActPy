from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from PySide6 import QtWidgets
import re
from collections.abc import Callable
import polars as pl
from polars.exceptions import PolarsError

from .cutmanager import CutManager

# Open windows, so they are not garbage collected
_open: list["CutUI"] = []


class CutUI(QtWidgets.QWidget):
    def __init__(
        self,
        cutman: CutManager,
        on_apply: Callable[[pl.Expr, str], tuple[int, int] | None] | None = None,
        figs: list[Figure] | None = None,
    ) -> None:
        super().__init__()
        # Hold cut manager ref
        self.cutman = cutman
        # What clicking "Apply to df" does. Returns (passed, total) events, None if not applied
        self.on_apply = on_apply
        # External list of figures to scan
        self.figs = figs
        # Store axes
        self.axes: list[Axes] = []

        # Title
        self.setWindowTitle("CutManagerUI")

        # Add to global variable to ensure they are not affected by garbage collection. They are removed on closeEvent
        _open.append(self)

        # Initialize widgets
        self.cut_list = QtWidgets.QListWidget()
        # A click selects or unselects a cut: Apply combines all the selected ones
        self.cut_list.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.MultiSelection
        )
        # Common exprs: a click puts one into the expr field
        self.expr_list = QtWidgets.QListWidget()
        self.expr_list.itemClicked.connect(lambda item: self.expr_edit.setText(item.text()))
        self.ax_list = QtWidgets.QListWidget()
        self.ax_list.currentRowChanged.connect(self._hint_cols)
        self.xcol_edit = QtWidgets.QLineEdit(placeholderText="x")
        self.ycol_edit = QtWidgets.QLineEdit(placeholderText="y")
        self.file_edit = QtWidgets.QLineEdit(placeholderText="file")
        # A SQL-like expression to apply to the df
        self.expr_edit = QtWidgets.QLineEdit(placeholderText="expr")
        # Informative: what Apply would use now, and the result of the last Apply
        self.selection_label = QtWidgets.QLabel()
        self.status_bar = QtWidgets.QStatusBar()
        self.cut_list.itemSelectionChanged.connect(self._show_selection)
        self.expr_edit.textChanged.connect(self._show_selection)
        buttons = QtWidgets.QVBoxLayout()
        for name, slot in [
            ("Close", self.close),
            ("Refresh", self.refresh),
            ("Draw on ax", self.draw),
            ("Apply to df", self.apply_to_df),
            ("Create", self.create_cut),
        ]:
            button = QtWidgets.QPushButton(name)
            button.clicked.connect(slot)
            # Add shortcut for closing
            if name == "Close":
                button.setShortcut("q")
            buttons.addWidget(button)
        # Add fields to be filled
        buttons.addWidget(self.xcol_edit)
        buttons.addWidget(self.ycol_edit)
        buttons.addWidget(self.file_edit)
        buttons.addWidget(self.expr_edit)
        buttons.addStretch()

        # Left: cut files and common exprs below, centre: buttons, right: axes
        lists = QtWidgets.QVBoxLayout()
        lists.addWidget(self.cut_list)
        lists.addWidget(self.expr_list)
        columns = QtWidgets.QHBoxLayout()
        columns.addLayout(lists)
        columns.addLayout(buttons)
        columns.addWidget(self.ax_list)
        # Below: current selection and status bar
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(columns)
        layout.addWidget(self.selection_label)
        layout.addWidget(self.status_bar)
        self.refresh()
        self._show_selection()

        # Resize
        self.resize(800, 300)

    def refresh(self) -> None:
        """Scan the cut dir and the axes of the open figures"""
        # Cut directory, keeping the selected cuts selected
        selected = {item.text() for item in self.cut_list.selectedItems()}
        self.cut_list.clear()
        self.cut_list.addItems(
            [p.stem for p in sorted(self.cutman.cut_dir.glob("*.json"))]
        )
        for i in range(self.cut_list.count()):
            item = self.cut_list.item(i)
            item.setSelected(item.text() in selected)

        # Common exprs
        self.expr_list.clear()
        self.expr_list.addItems(self.cutman.load_exprs())

        # Figures and axes
        self.ax_list.clear()
        self.axes.clear()
        if self.figs is None:
            n_figs = [(n, plt.figure(n)) for n in plt.get_fignums()]
        else:
            n_figs = list(enumerate(self.figs, start=1))
        for n, fig in n_figs:
            # Skip colorbars
            axes = [
                ax
                for ax in fig.axes
                if not hasattr(ax, "_colorbar") and ax.get_visible()
            ]
            for i, ax in enumerate(axes):
                # Grid position (row, col) as in axs[r, c], else plain index
                spec = ax.get_subplotspec()
                # A colorbar nests the axes in a sub-grid: take its position in the figure grid
                spec = spec.get_topmost_subplotspec() if spec else None
                pos = (
                    f"[{spec.rowspan.start},{spec.colspan.start}]" if spec else f"[{i}]"
                )
                label = ax.get_title() or f"{ax.get_xlabel()} vs {ax.get_ylabel()}"
                self.ax_list.addItem(f"{n} {pos}  {label}")
                self.axes.append(ax)

    def _selected_ax(self) -> Axes | None:
        row = self.ax_list.currentRow()
        return self.axes[row] if row >= 0 else None

    def _hint_cols(self) -> None:
        ax = self._selected_ax()
        if ax is None:
            return
        # xlabel
        xlabel = ax.get_xlabel()
        # ylabel
        ylabel = ax.get_ylabel()
        # Apply
        for edit, label in [(self.xcol_edit, xlabel), (self.ycol_edit, ylabel)]:
            col = re.split(r"[\([{:]", label, maxsplit=1)[0].strip()
            edit.setText(col)

    def draw(self) -> None:
        """Draw the selected cuts on the selected axes"""
        names, ax = self._selection()[0], self._selected_ax()
        if not names or ax is None:
            return
        for name in names:
            self.cutman.read(name, name)
            self.cutman.plot(ax, name)
        ax.figure.canvas.draw_idle()

    def create_cut(self) -> None:
        """Create a cut on the selected axes, saved to the given file"""
        ax = self._selected_ax()
        xcol = self.xcol_edit.text().strip()
        ycol = self.ycol_edit.text().strip()
        file = self.file_edit.text().strip()
        if ax is None or not xcol or not ycol or not file:
            return
        self.cutman.create(ax, x=xcol, y=ycol, file=file)
        ax.figure.canvas.draw_idle()

    def _selection(self) -> tuple[list[str], str, str]:
        """Return the selected cut names, the entered expr and their label"""
        text = self.expr_edit.text().strip()
        names = [item.text() for item in self.cut_list.selectedItems()]
        # Label, e.g. "band & tail & PCA1 > 60"
        label = " & ".join(names + ([text] if text else []))
        return names, text, label

    def _show_selection(self) -> None:
        label = self._selection()[2]
        self.selection_label.setText(f"Selection: {label or 'none'}")

    def apply_to_df(self) -> None:
        """Apply the selected cuts and the entered expr to df, all combined"""
        names, text, label = self._selection()
        if not label:
            return
        # Then apply
        try:
            exprs = []
            for name in names:
                # Cut files may be new or edited since the CutManager was built
                self.cutman.read(name, name)
                exprs.append(self.cutman.make_expr(name))
            if text:
                exprs.append(pl.sql_expr(text))
            # True only where all of them are
            expr = pl.all_horizontal(exprs)
            # actpy-plotter mode
            if self.on_apply is not None:
                counts = self.on_apply(expr, label)

            elif self.cutman._df is None or self.cutman._grid is None:
                raise ValueError("No dataframe or grid set in CutManager")
            else:
                # Macros mode: a single cut by name, so the plot title shows it
                which = names[0] if names == [label] else expr
                df = self.cutman.apply_plot(which, self.cutman._df, self.cutman._grid)
                counts = (len(df), len(self.cutman._df))
        except (ValueError, KeyError, PolarsError) as e:
            QtWidgets.QMessageBox.warning(self, "CutManagerUI", str(e))
            return
        if counts is not None:
            passed, total = counts
            percent = 100 * passed / total if total else 0.0
            message = f"{label}: {percent:.1f}% passed ({passed} of {total} events)"
            self.status_bar.showMessage(message)
            print(message)
        # List the new figure
        self.refresh()

    def closeEvent(self, event) -> None:
        _open.remove(self)
        super().closeEvent(event)
