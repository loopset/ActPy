import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from PySide6 import QtWidgets
import re

from .cutmanager import CutManager

# Open windows, so they are not garbage collected
_open: list["CutUI"] = []


class CutUI(QtWidgets.QWidget):
    def __init__(self, cutman: CutManager) -> None:
        super().__init__()
        self.cutman = cutman
        self.axes: list[Axes] = []
        self.setWindowTitle("CutManagerUI")
        _open.append(self)

        # Initialize widgets
        self.cut_list = QtWidgets.QListWidget()
        self.ax_list = QtWidgets.QListWidget()
        self.ax_list.currentRowChanged.connect(self._hint_cols)
        self.xcol_edit = QtWidgets.QLineEdit(placeholderText="x")
        self.ycol_edit = QtWidgets.QLineEdit(placeholderText="y")
        self.file_edit = QtWidgets.QLineEdit(placeholderText="file")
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
        buttons.addStretch()

        # Left: cut files, centre: buttons, right: axes
        layout = QtWidgets.QHBoxLayout(self)
        layout.addWidget(self.cut_list)
        layout.addLayout(buttons)
        layout.addWidget(self.ax_list)
        self.refresh()

        # Resize
        self.resize(800, 300)

    def refresh(self) -> None:
        """Scan the cut dir and the axes of the open figures"""
        self.cut_list.clear()
        self.cut_list.addItems(
            [p.stem for p in sorted(self.cutman.cut_dir.glob("*.json"))]
        )
        self.ax_list.clear()
        self.axes.clear()
        for n in plt.get_fignums():
            # Skip colorbars
            axes = [ax for ax in plt.figure(n).axes if not hasattr(ax, "_colorbar")]
            for i, ax in enumerate(axes):
                # Grid position (row, col) as in axs[r, c], else plain index
                spec = ax.get_subplotspec()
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
        """Draw the selected cut on the selected axes"""
        item, ax = self.cut_list.currentItem(), self._selected_ax()
        if item is None or ax is None:
            return
        self.cutman.read(item.text(), item.text())
        self.cutman.plot(ax, item.text())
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

    def apply_to_df(self) -> None:
        """Apply the selected cut to the dataframe and print the number of events"""
        item = self.cut_list.currentItem()
        if item is None:
            return
        name = item.text()
        if self.cutman._df is None or self.cutman._grid is None:
            # Show the error in the window, not only in the terminal
            QtWidgets.QMessageBox.warning(self, "CutManagerUI", "No dataframe or grid set in CutManager")
            return
        df = self.cutman.apply_plot(name, self.cutman._df, self.cutman._grid)
        print(f"Cut {name}: {len(df)} of {len(self.cutman._df)} events")
        # List the new figure
        self.refresh()

    def closeEvent(self, event) -> None:
        _open.remove(self)
        super().closeEvent(event)
