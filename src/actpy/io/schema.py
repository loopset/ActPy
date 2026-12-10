import polars as pl

# Data types and structure of each channel's information (aka a hit)
HIT_SCHEMA = pl.Schema(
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

HIT = pl.Struct(dict(HIT_SCHEMA))

EVENT_SCHEMA = pl.Schema(
    {
        "run": pl.UInt32,
        "event": pl.UInt32,
        "hits": pl.List(HIT),
    }
)
