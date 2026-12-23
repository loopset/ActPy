from .datamanager import DataManager
import polars as pl
import numpy as np


class DataIterator:
    def __init__(self, dataman: DataManager) -> None:
        # {run: allowed entries}, skipping runs without any (no valid entry to stand on)
        self.run_entries: dict[int, np.ndarray] = {
            run: entries
            for run in dataman.runs
            if len(entries := dataman.entries(run)) > 0
        }
        self.runs: list[int] = list(self.run_entries)
        # Current state
        self.run_idx = 0
        self.entry_idx = 0

    @property
    def current(self) -> tuple[int, int]:
        run = self.runs[self.run_idx]
        return run, int(self.run_entries[run][self.entry_idx])

    def next(self) -> bool:
        run = self.runs[self.run_idx]
        if self.entry_idx + 1 < len(self.run_entries[run]):
            self.entry_idx += 1
            return True
        # If not, pass to next run if possible
        if self.run_idx + 1 < len(self.runs):
            self.run_idx += 1
            self.entry_idx = 0
            return True
        # Else, reached end of dataset
        return False

    def previous(self) -> bool:
        if self.entry_idx - 1 >= 0:
            self.entry_idx -= 1
            return True
        # If not, pass to previous run if possible
        if self.run_idx - 1 >= 0:
            self.run_idx -= 1
            self.entry_idx = len(self.run_entries[self.runs[self.run_idx]]) - 1
            return True
        # Else, reached start of dataset
        return False

    def goto_entry(self, run: int, entry: int) -> bool:
        if run not in self.run_entries:
            return False
        entries = self.run_entries[run]
        idx = int(np.searchsorted(entries, entry))
        if idx < len(entries) and entries[idx] == entry:
            self.run_idx = self.runs.index(run)
            self.entry_idx = idx
            return True
        return False

    def goto_run(self, run: int) -> bool:
        if run not in self.run_entries:
            return False
        self.run_idx = self.runs.index(run)
        self.entry_idx = 0
        return True

    def __repr__(self) -> str:
        run, entry = self.current
        return f"DataIt(run={run}, entry={entry})"


class DataWrapper:
    def __init__(self, dataman: DataManager) -> None:
        self.dataman = dataman
        self.it = DataIterator(dataman)
        # Run currently loaded
        run, _ = self.it.current
        self._run = run
        self._df: pl.DataFrame = dataman.load_run(run)
        self._df_all: pl.DataFrame = dataman.load_all_runs()
        return

    def _load(self) -> None:
        run, _ = self.it.current
        if run != self._run:
            self._df = self.dataman.load_run(run)
            self._run = run
        return

    def next(self) -> bool:
        moved = self.it.next()
        if moved:
            self._load()  # only reads a new df if run changed
        return moved

    def previous(self) -> bool:
        moved = self.it.previous()
        if moved:
            self._load()
        return moved

    def goto_entry(self, run: int, entry: int) -> bool:
        moved = self.it.goto_entry(run, entry)
        if moved:
            self._load()
        return moved

    def goto_run(self, run: int) -> bool:
        moved = self.it.goto_run(run)
        if moved:
            self._load()
        return moved

    def goto_event(self, run: int, event: int) -> bool:
        current = self.it.current
        # Go to the run through the wrapper, so its DataFrame is loaded
        if not self.goto_run(run):
            return False  # already failed at run level
        # Run is there so look for event in polars
        events = self._df["event"]
        entry = events.search_sorted(event)
        if (
            entry < len(events)
            and events[entry] == event
            and self.goto_entry(run, entry)
        ):
            return True
        # If failed, restore current state
        self.goto_entry(*current)
        return False

    # Current event
    @property
    def run(self) -> int:
        return self.it.current[0]

    @property
    def entry(self) -> int:
        return self.it.current[1]

    @property
    def event(self) -> int:
        return self._df["event"][self.entry]

    @property
    def voxels(self) -> pl.DataFrame:
        # List of voxel structs of this entry -> one row per voxel
        return self._df["voxels"][self.entry].struct.unnest()

    def __repr__(self) -> str:
        n_voxels = self._df["voxels"].list.len()[self.entry]
        return f"DataWrapper(run={self.run}, entry={self.entry}, event={self.event}, voxels={n_voxels})"
