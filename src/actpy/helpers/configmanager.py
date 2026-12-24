from pathlib import Path
import re
import tomllib
from dataclasses import dataclass
from actpy.utils import find_config_dir

FILE_PATTERN = re.compile(r"run_(\d{4})")


# Frozen so we must explicitly call dataclasses.replace(obj, key=val) to update values
@dataclass(frozen=True)
class RunConfig:
    ana_thresh: float  # analysis threshold
    drift_velocity: float  # drift velocity [mm/us]
    qtot_mode: int  # total charge mode
    qtot_thresh: float  # total charge threshold

    @classmethod
    def from_file(cls, path: Path) -> "RunConfig":
        """Read JG config file format"""
        values = [
            v
            for line in path.read_text().splitlines()
            for v in line.split("#")[0].split()
        ]
        thresh, drift, mode, qthresh, _ = values
        return cls(float(thresh), float(drift), int(mode), float(qthresh))


class ConfigManager:
    def __init__(self, config_file: str | Path | None = None) -> None:
        """Read the config: a TOML file, or a directory holding config.toml. None: configs/ found upwards"""
        self.toml: dict = {}
        self.config: dict[int, RunConfig] = {}
        self._parse_config(
            config_file if config_file is not None else find_config_dir()
        )

    def _parse_config(self, config: str | Path) -> None:
        config = Path(config)
        if config.is_dir():
            config /= "config.toml"
        with open(config, "rb") as f:
            self.toml = tomllib.load(f)
        # Read default config: one run_XXXX.dat file per run in this dir
        default = Path(self.toml["default"])
        if not default.is_dir():
            raise FileNotFoundError(f"Default config dir {default} does not exist")
        self.config = {
            int(match.group(1)): RunConfig.from_file(file)
            for file in sorted(default.glob("run_*.dat"))
            if (match := FILE_PATTERN.fullmatch(file.stem))
        }
        if not self.config:
            raise ValueError(f"No run_XXXX.dat files found in {default}")

    def get(self, run: int) -> RunConfig:
        if run in self.config:
            return self.config[run]
        else:
            raise KeyError(f"Run {run} not found in config")
