import numpy as np
import polars as pl


def voxel_values(field: str, alias: str | None = None) -> pl.Expr:
    """List of one voxel field per event"""
    # Alias bc expressions are always named after the starting col
    return (
        pl.col("voxels")
        .list.eval(pl.element().struct.field(field))
        .alias(field if alias is None else alias)
    )


def voxel_mean(field: str, alias: str | None = None) -> pl.Expr:
    """Mean of one voxel field per event, NaN if there are no voxels"""
    return (
        voxel_values(field)
        .list.mean()
        .fill_null(np.nan)
        .alias(f"{field[0].capitalize() if alias is None else alias}mean")
    )


def voxel_sum(field: str, alias: str | None = None) -> pl.Expr:
    """Sum of one voxel field per event, 0 if there are no voxels"""
    return (
        voxel_values(field)
        .list.sum()
        .alias(f"{field[0].capitalize() if alias is None else alias}sum")
    )


def voxel_max(field: str, alias: str | None = None) -> pl.Expr:
    """Max of one voxel field per event, NaN if there are no voxels"""
    return (
        voxel_values(field)
        .list.max()
        .fill_null(np.nan)
        .alias(f"{field[0].capitalize() if alias is None else alias}max")
    )


def voxel_min(field: str, alias: str | None = None) -> pl.Expr:
    """Min of one voxel field per event, NaN if there are no voxels"""
    return (
        voxel_values(field)
        .list.min()
        .fill_null(np.nan)
        .alias(f"{field[0].capitalize() if alias is None else alias}min")
    )


def voxel_range(field: str, alias: str | None = None) -> pl.Expr:
    """Max minus min of one voxel field per event, NaN if there are no voxels"""
    values = voxel_values(field)
    return (
        (values.list.max() - values.list.min())
        .fill_null(np.nan)
        .alias(f"{field[0].capitalize() if alias is None else alias}len")
    )
