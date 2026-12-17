from pathlib import Path
import polars as pl
import re
import tomllib
from enum import StrEnum
import numpy as np


class DataMode(StrEnum):
    RAW = "raw"
    CONVERT = "convert"
    DEFINE = "define"
    CUT = "cut"
    NONE = "none"


FILE_PATTERN = re.compile(r"run_(\d{4})")
# mode -> (input mode, output mode)
FLOW = {
    DataMode.CONVERT: (DataMode.RAW, DataMode.CONVERT),
    DataMode.DEFINE: (DataMode.CONVERT, DataMode.DEFINE),
    DataMode.CUT: (DataMode.DEFINE, DataMode.NONE),
}


class DataManager:
    def __init__(self, config_file: str | Path) -> None:
        """Read the data config: a TOML file, or a directory holding data.toml"""
        self.config: dict = {}
        self.mode = DataMode.NONE
        self.runs: list[int] = []
        self.paths: dict[str, Path] = {}
        self.input: dict[int, Path] = {}
        self.manual: pl.DataFrame | None = None
        self._parse_config(config_file)

    def _parse_config(self, config_path: str | Path) -> None:
        config_path = Path(config_path)
        if config_path.is_dir():
            config_path /= "data.toml"
        with open(config_path, "rb") as f:
            self.config = tomllib.load(f)
        # Mode: a wrong value in the file fails here
        self.mode = DataMode(self.config["mode"])
        # List runs, without the excluded ones
        first, last = self.config["runs"]
        exclude = set(self.config.get("exclude", []))
        self.runs = [run for run in range(first, last + 1) if run not in exclude]
        # Load manual list if specified (space separated, with a "run event" header)
        if "manual" in self.config:
            manual_path = Path(self.config["manual"])
            # A relative path is relative to the config file, not to where we run
            if not manual_path.is_absolute():
                manual_path = config_path.parent / manual_path
            self.manual = pl.read_csv(manual_path, separator=" ")
            # Keep only configured runs that appear in the list
            listed = set(self.manual["run"].to_list())
            self.runs = [run for run in self.runs if run in listed]
        # Each mode table is just a folder; FLOW says which is input and which output
        self.paths = {
            mode: Path(self.config[mode]["path"])
            for mode in DataMode
            if mode in self.config
        }
        if self.mode not in FLOW:
            raise ValueError(f"Mode {self.mode} has no input/output")
        self.input = self._parse_mode(FLOW[self.mode][0])
        # Every run asked for in the config must have its input file
        missing = [run for run in self.runs if run not in self.input]
        if missing:
            raise ValueError(
                f"Runs {missing} in config have no input file: add them to 'exclude'"
            )

    def _parse_mode(self, mode: DataMode) -> dict[int, Path]:
        if mode == DataMode.RAW:
            raise NotImplementedError("Raw ROOT input is not supported yet")
        return self._parse_parquet(self.paths[mode])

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
        if run not in self.input:
            raise KeyError(f"Run {run} input not known")
        return pl.scan_parquet(self.input[run]).select(pl.len()).collect().item()

    def entries(self, run: int) -> np.ndarray:
        """Returns the list of allowed entries to iterate over for a given run"""
        if self.manual is None:
            return np.arange(self.n_events(run))
        events = pl.scan_parquet(self.input[run]).select("event").collect()["event"]
        manual = self.manual.filter(pl.col("run") == run)["event"]
        overlap = events.is_in(manual).to_numpy()
        # And now return idx of True (1) values using this np function
        return np.flatnonzero(overlap)

    def load_run(self, run: int) -> pl.DataFrame:
        if run not in self.input:
            raise KeyError(f"Run {run} input not known")
        return pl.read_parquet(self.input[run])

    def out_path(self, run: int, mode: str | DataMode | None = None) -> Path:
        """Output file of run for mode (default: own mode)"""
        mode = self.mode if mode is None else DataMode(mode)
        return self.paths[FLOW[mode][1]] / f"run_{run:04d}.parquet"

    def read(
        self, mode: str | DataMode | None = None, output: bool = True
    ) -> pl.LazyFrame:
        """All selected runs in one lazy df, like a TChain. Input of mode (default: own mode), or its output if output=True"""
        mode = self.mode if mode is None else DataMode(mode)
        # FLOW pair: 0 is input, 1 is output
        files = self._parse_mode(FLOW[mode][int(output)])
        missing = [run for run in self.runs if run not in files]
        if missing:
            side = "output" if output else "input"
            raise KeyError(f"Runs {missing} have no {side} file in mode {mode}")
        return pl.scan_parquet([files[run] for run in self.runs])

    def write(
        self, df: pl.DataFrame | pl.LazyFrame, mode: str | DataMode | None = None
    ) -> None:
        """Write one parquet per run in the output folder of mode (default: own mode), overwriting"""
        if isinstance(df, pl.LazyFrame):
            df = df.collect()
        # One pass split by run instead of a filter per run
        for (run,), part in df.partition_by("run", as_dict=True).items():
            path = self.out_path(run, mode)
            path.parent.mkdir(parents=True, exist_ok=True)
            part.write_parquet(path)

    def join(self, *modes: str | DataMode) -> pl.LazyFrame:
        base, *others = [self.read(mode, output=True) for mode in modes]
        for other in others:
            base = base.join(
                other, on=["run", "event"], how="left", maintain_order="left"
            )
        return base
