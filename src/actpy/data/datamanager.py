from pathlib import Path
import polars as pl
import re

FILE_PATTERN = re.compile(r"run_(\d{4})")


class DataManager:
    def __init__(self, data_dir: str | Path) -> None:
        """Scan a directory and get the .parquet files for each run"""
        self.data: dict[int, Path] = self._parse_dir(Path(data_dir))

    def _parse_dir(self, data_dir: Path) -> dict[int, Path]:
        ret: dict[int, Path] = {}
        for file in data_dir.glob("*.parquet"):
            if match := FILE_PATTERN.fullmatch(file.stem):
                run = int(match.group(1))
                ret[run] = file.resolve()
        # Sorted by run: the iterator relies on this order
        return dict(sorted(ret.items()))

    @property
    def runs(self) -> list[int]:
        return list(self.data.keys())

    def n_events(self, run: int) -> int:
        if run not in self.data:
            raise KeyError(f"Run {run} not known")
        scan = pl.scan_parquet(self.data[run])
        return scan.select(pl.len()).collect().item()

    def load_run(self, run: int) -> pl.DataFrame:
        if run not in self.data:
            raise KeyError(f"Run {run} not known")
        return pl.read_parquet(self.data[run])
