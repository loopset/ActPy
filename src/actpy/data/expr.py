import numpy as np
import polars as pl


def voxel_values(field: str) -> pl.Expr:
    """List of one voxel field per event"""
    # Alias bc expressions are always named after the starting col
    return pl.col("voxels").list.eval(pl.element().struct.field(field)).alias(field)


def voxel_mean(field: str) -> pl.Expr:
    """Mean of one voxel field per event, NaN if there are no voxels"""
    return voxel_values(field).list.mean().fill_null(np.nan).alias(f"mean_{field}")


def dim_range(dim: str) -> pl.Expr:
    """Max minus min of a list column"""
    return (pl.col(dim).list.max() - pl.col(dim).list.min()).alias(
        f"{dim.capitalize()}len"
    )


def dim_max(dim: str) -> pl.Expr:
    return pl.col(dim).list.max().alias(f"{dim.capitalize()}max")


def dim_min(dim: str) -> pl.Expr:
    return pl.col(dim).list.min().alias(f"{dim.capitalize()}min")
