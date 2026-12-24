from pathlib import Path
import polars as pl
import re
import tomllib
from enum import StrEnum
from actpy.utils import find_config_dir


class DataMode(StrEnum):
    RAW = "raw"
    CONVERT = "convert"
    DEFINE = "define"
    CUT = "cut"


FILE_PATTERN = re.compile(r"run_(\d{4})")
# Source data: only preprocess writes these
PROTECTED = (DataMode.RAW, DataMode.CONVERT)


class DataManager:
    def __init__(self, config_file: str | Path | None = None) -> None:
        """Read the data config: a TOML file, or a directory holding data.toml. None: configs/ found upwards"""
        self.config: dict = {}
        self.runs: list[int] = []
        self.paths: dict[DataMode, Path] = {}
        # For manual (run, event) selections
        self.manual: pl.DataFrame | None = None
        # For requested modes
        self.requested: list[DataMode] = []
        self.requested_files: dict[DataMode, dict[int, Path]] = {}
        self._parse_config(
            config_file if config_file is not None else find_config_dir()
        )

    def _parse_config(self, config_path: str | Path) -> None:
        config_path = Path(config_path)
        if config_path.is_dir():
            config_path /= "data.toml"
        with open(config_path, "rb") as f:
            self.config = tomllib.load(f)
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
        # Each mode is just a folder
        self.paths = {
            mode: Path(self.config[mode]["path"])
            for mode in DataMode
            if mode in self.config
        }

    def _parse_mode(self, mode: DataMode) -> dict[int, Path]:
        if mode == DataMode.RAW:
            raise NotImplementedError("Raw ROOT input is not supported yet")
        if mode not in self.paths:
            raise KeyError(f"No [{mode}] path in the data config")
        return self._parse_path_parquet(self.paths[mode])

    def _parse_path_parquet(self, data_dir: str | Path) -> dict[int, Path]:
        ret: dict[int, Path] = {}
        data_dir = Path(data_dir)
        if not data_dir.is_dir():
            raise FileNotFoundError(f"Data directory {data_dir} does not exist")
        for file in data_dir.glob("*.parquet"):
            if match := FILE_PATTERN.fullmatch(file.stem):
                run = int(match.group(1))
                ret[run] = file.resolve()
        # Sorted by run
        return dict(sorted(ret.items()))

    def _base(self, run: int) -> Path:
        """File of run in the first mode folder, which holds the events"""
        if not self.requested:
            raise ValueError("No modes requested: call request_modes first")
        files = self.requested_files[self.requested[0]]
        if run not in files:
            raise KeyError(f"Run {run} not known in {self.requested[0]}")
        return files[run]

    def request_modes(self, modes: list[DataMode]) -> None:
        # Requested folders
        self.requested = modes
        self.requested_files = {mode: self._parse_mode(mode) for mode in self.requested}
        # Ensure no missing runs in the first requested folder
        if self.requested:
            base = self.requested_files[self.requested[0]]
            missing = [run for run in self.runs if run not in base]
            if missing:
                raise ValueError(
                    f"Runs {missing} have no file in requested {self.requested[0]} mode"
                )

    def load_all_runs(self, apply_manual: bool = True) -> pl.DataFrame:
        """Return df over all runs joined on (run, event)
        - Defines entry column
        - Drops heavy voxels column
        - Applies manual selection if any and true
        """
        if not self.requested:
            raise ValueError("No modes requested: call request_modes first")
        df = (
            self.join(*self.requested)
            .with_columns(pl.int_range(pl.len()).over("run").alias("entry"))
            .drop("voxels")
        )
        if apply_manual:
            df = self.apply_manual(df)
        return df.collect()

    def load_run(self, run: int) -> pl.DataFrame:
        """Return df for ONE run with expensive columns: voxels"""
        df = pl.scan_parquet(self._base(run)).select("run", "event", "voxels")
        return df.collect()

    def apply_manual(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Filter a df to only include events in the manual list"""
        if self.manual is None:
            return df
        # Semi method is the correct one here. See polars docs
        return df.join(self.manual.lazy(), on=["run", "event"], how="semi")

    def out_path(self, run: int, mode: str | DataMode) -> Path:
        return self.paths[DataMode(mode)] / f"run_{run:04d}.parquet"

    def read(self, mode: str | DataMode) -> pl.LazyFrame:
        """All selected runs of a folder in one lazy df, like a TChain"""
        mode = DataMode(mode)
        files = self._parse_mode(mode)
        missing = [run for run in self.runs if run not in files]
        if missing:
            raise KeyError(f"Runs {missing} have no file in {mode}")
        return pl.scan_parquet([files[run] for run in self.runs])

    def write(self, df: pl.DataFrame | pl.LazyFrame, mode: str | DataMode) -> None:
        """Write one parquet per run in the folder of mode, overwriting"""
        mode = DataMode(mode)
        if mode in PROTECTED:
            raise PermissionError(f"Refusing to overwrite {mode} data: use preprocess")
        if isinstance(df, pl.LazyFrame):
            df = df.collect()
        # One pass split by run instead of a filter per run
        for (run,), part in df.partition_by("run", as_dict=True).items():
            path = self.out_path(run, mode)
            path.parent.mkdir(parents=True, exist_ok=True)
            part.write_parquet(path)

    def join(self, *modes: str | DataMode) -> pl.LazyFrame:
        """Join the folders of several modes on (run, event), first one is the base"""
        base, *others = [self.read(mode) for mode in modes]
        for other in others:
            base = base.join(
                other, on=["run", "event"], how="left", maintain_order="left"
            )
        return base
