from dataclasses import dataclass
import polars as pl

# SCHEMA for writing TPCEvent to parquet file
TPCEVENT_SCHEMA = pl.Schema({
    "run": pl.UInt32,
    "event": pl.UInt32,
    "x": pl.List(pl.Int16),
    "y": pl.List(pl.Int16),
    "time": pl.List(pl.Float32),
    "ampl": pl.List(pl.Float32),
    "qtot": pl.List(pl.Float32),
    "qwid": pl.List(pl.Float32),
    "satur": pl.List(pl.Boolean),
})

@dataclass
class Signal:
    time: float
    ampl: float
    qtot: float
    qwid: float
    satur: bool

    def to_dict(self) -> dict:
        return dict(vars(self))

    @classmethod
    def from_dict(cls, d: dict) -> "Signal":
        return cls(**d)


@dataclass
class Channel:
    x: int
    y: int
    signals: list[Signal]

    def to_dict(self) -> dict:
        return {
            "x": self.x,
            "y": self.y,
            "signals": [s.to_dict() for s in self.signals],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Channel":
        return cls(
            x=d["x"],
            y=d["y"],
            signals=[Signal.from_dict(s) for s in d["signals"]],
        )


@dataclass
class TPCEvent:
    run: int
    event: int
    channels: list[Channel]

    def to_dict(self) -> dict:
        return {
            "run": self.run,
            "event": self.event,
            "channels": [c.to_dict() for c in self.channels],
        }

    def to_row(self) -> dict:
        cs = [(c, s) for c in self.channels for s in c.signals]
        return {
            "run": self.run,
            "event": self.event,
            "x": [c.x for c, _ in cs],
            "y": [c.y for c, _ in cs],
            "time": [s.time for _, s in cs],
            "ampl": [s.ampl for _, s in cs],
            "qtot": [s.qtot for _, s in cs],
            "qwid": [s.qwid for _, s in cs],
            "satur": [s.satur for _, s in cs],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TPCEvent":
        return cls(
            run=d["run"],
            event=d["event"],
            channels=[Channel.from_dict(c) for c in d["channels"]],
        )
