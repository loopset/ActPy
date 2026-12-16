from pathlib import Path
import polars as pl
import re
import tomllib
from enum import StrEnum


class DataMode(StrEnum):
    PREPROCESS = "preprocess"


FILE_PATTERN = re.compile(r"run_(\d{4})")


class DataManager:
    def __init__(self, config_file: str | Path) -> None:
        """Read the data config: a TOML file, or a directory holding data.toml"""
        self.config: dict = {}
        self.mode = DataMode.PREPROCESS
        self.runs: list[int] = []
        self.input: dict[int, Path] = {}
        self.output: dict[int, Path] = {}
        self._parse_config(config_file)

    def _parse_config(self, config: str | Path) -> None:
        config = Path(config)
        if config.is_dir():
            config /= "data.toml"
        with open(config, "rb") as f:
            self.config = tomllib.load(f)
        # Mode: a wrong value in the file fails here
        self.mode = DataMode(self.config["mode"])
        # List runs, without the excluded ones
        first, last = self.config["runs"]
        exclude = set(self.config.get("exclude", []))
        self.runs = [run for run in range(first, last + 1) if run not in exclude]
        # Init input/output
        self._init_input()
        self._init_output()
        # Every run asked for in the config must have its file
        missing = [run for run in self.runs if run not in self.output]
        if missing:
            raise ValueError(
                f"Runs {missing} in config have no output file: add them to 'exclude'"
            )

    def _init_input(self) -> None:
        match self.mode:
            case DataMode.PREPROCESS:
                return  # not implemented yet
            case _:
                raise ValueError(f"Unknown mode: {self.mode}")

    def _init_output(self) -> None:
        match self.mode:
            case DataMode.PREPROCESS:
                self.output = self._parse_parquet(self.config["preprocess"]["output"])
            case _:
                raise ValueError(f"Unknown mode: {self.mode}")

    def _parse_parquet(self, data_dir: str | Path) -> dict[int, Path]:
        ret: dict[int, Path] = {}
        data_dir = Path(data_dir)
        if not data_dir.is_dir():
            raise FileNotFoundError(f"Data directory {data_dir} does not exist")
        for file in data_dir.glob("*.parquet"):
            if match := FILE_PATTERN.fullmatch(file.stem):
                run = int(match.group(1))
                ret[run] = file.resolve()
        # Sorted by run: the iterator relies on this order
        return dict(sorted(ret.items()))

    def n_events(self, run: int) -> int:
        if run not in self.output:
            raise KeyError(f"Run {run} output not known")
        scan = pl.scan_parquet(self.output[run])
        return scan.select(pl.len()).collect().item()

    def load_input(self, run: int) -> pl.DataFrame:
        # Input is raw ROOT files for now: no reader yet
        raise NotImplementedError("Loading input data is not implemented yet")

    def load_output(self, run: int) -> pl.DataFrame:
        if run not in self.output:
            raise KeyError(f"Run {run} output not known")
        return pl.read_parquet(self.output[run])

    def load_run(self, run: int) -> pl.DataFrame:
        """This is just a wrapper of load_output"""
        return self.load_output(run)
