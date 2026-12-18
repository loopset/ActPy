import numpy as np
import polars as pl


def voxel_values(field: str) -> pl.Expr:
    """List of one voxel field per event"""
    # Alias bc expressions are always named after the starting col
    return pl.col("voxels").list.eval(pl.element().struct.field(field)).alias(field)


def voxel_mean(field: str) -> pl.Expr:
    """Mean of one voxel field per event, NaN if there are no voxels"""
    return voxel_values(field).list.mean().fill_null(np.nan).alias(f"{field}mean")


def voxel_sum(field: str) -> pl.Expr:
    """Sum of one voxel field per event, 0 if there are no voxels"""
    return voxel_values(field).list.sum().alias(f"{field}sum")


def voxel_max(field: str) -> pl.Expr:
    """Max of one voxel field per event, NaN if there are no voxels"""
    return voxel_values(field).list.max().fill_null(np.nan).alias(f"{field}max")


def voxel_min(field: str) -> pl.Expr:
    """Min of one voxel field per event, NaN if there are no voxels"""
    return voxel_values(field).list.min().fill_null(np.nan).alias(f"{field}min")


def voxel_range(field: str) -> pl.Expr:
    """Max minus min of one voxel field per event, NaN if there are no voxels"""
    values = voxel_values(field)
    return (
        (values.list.max() - values.list.min()).fill_null(np.nan).alias(f"{field}range")
    )

