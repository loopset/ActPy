import polars as pl

# Data types and structure of each channel's information (aka a voxel)
VOXEL_SCHEMA = pl.Schema(
    {
        "x": pl.Int16,
        "y": pl.Int16,
        "time": pl.Float32,
        "ampl": pl.Float32,
        "qtot": pl.Float32,
        "qwid": pl.Float32,
        "satur": pl.UInt16,
    }
)

VOXEL = pl.Struct(dict(VOXEL_SCHEMA))

EVENT_SCHEMA = pl.Schema(
    {
        "run": pl.UInt32,
        "event": pl.UInt32,
        "voxels": pl.List(VOXEL),
    }
)
