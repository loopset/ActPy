import re
from pathlib import Path
import numpy as np
import uproot
import polars as pl

from .schema import HIT_SCHEMA, EVENT_SCHEMA

# Assume JG data come always in run_0000/event_000000.root format
RUN_PATTERN = re.compile(r"run_(\d{4})")
EVENT_PATTERN = re.compile(r"event_(\d{6})")

# Names of histos and their path in the root file
HIST_DIR = "GET/Proj"
HIST_VARS = ("time", "ampl", "qtot", "qwid", "satur")

Pair = tuple[int, Path]


def get_run_event_dict(home_dir: Path) -> dict[int, list[Pair]]:
    ret: dict[int, list[Pair]] = {}
    for run_dir in home_dir.iterdir():
        run_match = RUN_PATTERN.fullmatch(run_dir.name)
        if not (run_dir.is_dir() and run_match):
            continue
        run = int(run_match.group(1))
        events = [
            (int(event_match.group(1)), path)
            for path in run_dir.glob("*.root")
            if (event_match := EVENT_PATTERN.fullmatch(path.stem))
        ]
        ret[run] = sorted(events, key=lambda x: x[0])
    # Ensure sorting of runs
    sorted_ret = dict(sorted(ret.items(), key=lambda x: x[0]))
    return sorted_ret


def root_to_hists(path: Path) -> dict[str, np.ndarray]:
    with uproot.open(path) as f:
        return {var: f[f"{HIST_DIR}/XY{var}"].values() for var in HIST_VARS}  # type: ignore


def hists_to_hits(hists: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    # Only non-empty bins in one of the hists, take time as reference
    xs, ys = np.nonzero(hists["time"] > 0)

    return {"x": xs, "y": ys} | {var: hists[var][xs, ys] for var in HIST_VARS}


def preprocess_run(run: int, events: list[Pair], outfile: Path) -> Path:

    if not events:
        raise ValueError(f"run {run} has no events")
    
    # 1-> Store each event in an accumulator dict
    acc: dict[str, list[np.ndarray]] = {
        var: [] for var in ["event", *HIT_SCHEMA.keys()]
    }
    for event, path in events:
        hists = root_to_hists(path)
        hits = hists_to_hits(hists)
        for var, values in hits.items():
            acc[var].append(values)
        # And add event number REPEATED for each hit
        acc["event"].append(np.full(len(hits["x"]), event))

    # 2-> Flatten the table: one row per HIT
    # And cast to the correct types
    flat = pl.DataFrame(
        {name: np.concatenate(arrays) for name, arrays in acc.items()}
    ).cast({"event": pl.UInt32, **HIT_SCHEMA})

    # 3-> Group per event into struct of type HIT_SCHEMA
    grouped = flat.group_by("event", maintain_order=True).agg(
        hits=pl.struct(*HIT_SCHEMA)
    )

    # 4-> recover events with empy hits (IA recommendation)
    all_events = pl.DataFrame({"event": [event for event, _ in events]}).cast(
        {"event": pl.UInt32}
    )
    table = (
        # Join all events with the grouped so empty events are "null"
        all_events.join(grouped, on="event", how="left", maintain_order="left")
        # Define run col. Hits col with "null" as empty list
        .with_columns(
            run=pl.lit(run, dtype=pl.UInt32),
            hits=pl.col("hits").fill_null(pl.lit([], dtype=EVENT_SCHEMA["hits"])),
        )
        # Select is just to order columns in the SCHEMA orde
        .select(EVENT_SCHEMA.names())
        # Safety cast to ensure the schema is correct
        .cast(EVENT_SCHEMA)
    )

    # 5-> Write to file
    table.write_parquet(outfile, compression="zstd")
    return outfile
