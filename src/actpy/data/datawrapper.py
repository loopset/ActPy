from .datamanager import DataManager
import polars as pl


class DataWrapper:
    def __init__(self, dataman: DataManager) -> None:
        self.dataman = dataman
        # All events of the requested runs, after the manual list if any
        self._df_all: pl.DataFrame = dataman.load_all_runs()
        # df with current filter
        self._df_filter: pl.DataFrame = self._df_all
        # df of current run
        self._run: int | None = None
        self._df_run: pl.DataFrame = pl.DataFrame()
        # iterator
        self._i: int = 0
        # First call
        self._load()

    def _load(self) -> None:
        """Load the voxels of the current run, if it changed"""
        run = self._df_filter["run"][self._i]
        if run != self._run:
            self._df_run = self.dataman.load_run(run)
            self._run = run

    def apply_filter(self, expr: pl.Expr | None) -> bool:
        """Keep only the events passing expr, all if None. False and unchanged if none pass"""
        df = self._df_all if expr is None else self._df_all.filter(expr)
        if not len(df):
            return False
        self._df_filter = df
        self._i = 0
        self._load()
        return True

    def next(self) -> bool:
        if self._i + 1 < len(self._df_filter):
            self._i += 1
            self._load()
            return True
        return False

    def previous(self) -> bool:
        if self._i - 1 >= 0:
            self._i -= 1
            self._load()
            return True
        return False

    def _goto_mask(self, mask: pl.Series) -> bool:
        idxs = mask.arg_true()
        if len(idxs) == 0:
            return False
        idx = int(idxs[0])
        self._i = idx
        self._load()
        return True

    def goto_entry(self, run: int, entry: int) -> bool:
        mask = (self._df_filter["run"] == run) & (self._df_filter["entry"] == entry)
        return self._goto_mask(mask)

    def goto_event(self, run: int, event: int) -> bool:
        mask = (self._df_filter["run"] == run) & (self._df_filter["event"] == event)
        return self._goto_mask(mask)

    def goto_run(self, run: int) -> bool:
        mask = self._df_filter["run"] == run
        return self._goto_mask(mask)

    # Current event
    @property
    def run(self) -> int:
        return self._df_filter["run"][self._i]

    @property
    def entry(self) -> int:
        return self._df_filter["entry"][self._i]

    @property
    def event(self) -> int:
        return self._df_filter["event"][self._i]

    @property
    def row(self) -> dict:
        """Current event: all its columns, except voxels"""
        return self._df_filter.row(self._i, named=True)

    # Selection
    @property
    def runs(self) -> list[int]:
        """Runs in the current selection, in order"""
        return self._df_filter["run"].unique(maintain_order=True).to_list()

    @property
    def index(self) -> int:
        """Position of the current event in the selection"""
        return self._i

    def __len__(self) -> int:
        return len(self._df_filter)

    @property
    def current(self) -> tuple[int, int, int]:
        return (self.run, self.entry, self.event)

    @property
    def voxels(self) -> pl.DataFrame:
        # Voxels of the current event, one row each
        return self._df_run["voxels"][self.entry].struct.unnest()

    def __repr__(self) -> str:
        return f"DataWrapper(run={self.run}, entry={self.entry}, event={self.event})"
