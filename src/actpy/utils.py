from pathlib import Path


def find_config_dir(start: str | Path | None = None, max_up: int = 3) -> Path:
    """Return the configs dir in start (cwd by default) or in one of its max_up parents"""
    start = Path(start or Path.cwd()).resolve()
    for folder in [start, *start.parents[:max_up]]:
        if (trial := folder / "configs").is_dir():
            return trial
    raise FileNotFoundError(f"No configs dir found in {start} or its {max_up} parents")
