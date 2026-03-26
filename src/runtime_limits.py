"""
Runtime guards for memory-sensitive offline training jobs.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

DEFAULT_MEMORY_LIMIT_GB = 12
DEFAULT_OFFLINE_SAMPLE_SIZE = 250_000


def apply_memory_limit(limit_gb: int = DEFAULT_MEMORY_LIMIT_GB) -> None:
    """
    Applies a soft/hard virtual memory limit for the current process on Unix.

    If the platform doesn't support `resource`, the function becomes a no-op.
    """
    try:
        import resource
    except ImportError:
        return

    limit_bytes = int(limit_gb * 1024**3)

    for limit_name in ("RLIMIT_AS", "RLIMIT_DATA", "RLIMIT_RSS"):
        resource_limit = getattr(resource, limit_name, None)
        if resource_limit is None:
            continue
        try:
            resource.setrlimit(resource_limit, (limit_bytes, limit_bytes))
        except (ValueError, OSError):
            continue


def apply_runtime_defaults(memory_limit_gb: int = DEFAULT_MEMORY_LIMIT_GB, threads: int = 2) -> None:
    """
    Applies conservative defaults for heavy offline jobs.
    """
    apply_memory_limit(memory_limit_gb)

    thread_value = str(max(1, threads))
    os.environ.setdefault("OMP_NUM_THREADS", thread_value)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", thread_value)
    os.environ.setdefault("MKL_NUM_THREADS", thread_value)
    os.environ.setdefault("NUMEXPR_NUM_THREADS", thread_value)


def optimize_dataframe_memory(
    df: pd.DataFrame,
    category_columns: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """
    Downcasts numeric columns and optionally converts selected object/string columns to category.
    """
    df = df.copy()

    int_columns = df.select_dtypes(include=["int64", "Int64"]).columns
    float_columns = df.select_dtypes(include=["float64"]).columns

    for col in int_columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")

    for col in float_columns:
        df[col] = pd.to_numeric(df[col], downcast="float")

    if category_columns:
        for col in category_columns:
            if col in df.columns and df[col].dtype.name in {"object", "string"}:
                df[col] = df[col].astype("category")

    return df


def ensure_float32(matrix: np.ndarray) -> np.ndarray:
    """Returns a float32 view/copy of matrix."""
    return np.asarray(matrix, dtype=np.float32)


def resolve_sample_size(
    env_names: Sequence[str],
    default: Optional[int] = None,
) -> Optional[int]:
    """
    Resolves sample size from one of env vars.

    Returns None if sampling is disabled or env var is not set.
    """
    for env_name in env_names:
        value = os.getenv(env_name)
        if value is None or value == "":
            continue
        parsed = int(value)
        if parsed <= 0:
            return None
        return parsed
    return default


def sample_dataframe(
    df: pd.DataFrame,
    sample_size: Optional[int],
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Randomly samples DataFrame rows if sample_size is provided.
    """
    if sample_size is None or len(df) <= sample_size:
        return df.reset_index(drop=True)
    return df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)


def _sampled_concat_from_chunks(
    chunks: Iterable[pd.DataFrame],
    sample_size: Optional[int],
    random_state: int,
) -> pd.DataFrame:
    """
    Keeps a uniform random sample across chunks using random keys.
    """
    reservoir = []
    rng = np.random.default_rng(random_state)

    for chunk in chunks:
        if sample_size is None:
            reservoir.append(chunk)
            continue

        chunk = chunk.copy()
        chunk["_sample_key"] = rng.random(len(chunk))
        reservoir.append(chunk)

        if sum(len(part) for part in reservoir) >= sample_size * 2:
            merged = pd.concat(reservoir, ignore_index=True)
            reservoir = [merged.nsmallest(sample_size, "_sample_key")]

    if not reservoir:
        return pd.DataFrame()

    merged = pd.concat(reservoir, ignore_index=True)
    if sample_size is not None and "_sample_key" in merged.columns:
        merged = merged.nsmallest(sample_size, "_sample_key")
    return merged.drop(columns="_sample_key", errors="ignore").reset_index(drop=True)


def read_feature_csv_optimized(
    path: str | Path,
    key_column: str = "party_rk",
    usecols: Optional[Iterable[str]] = None,
    chunksize: int = 250_000,
    sample_size: Optional[int] = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Reads wide feature CSVs with an explicit dtype map to avoid float64 chunk concatenation.

    All feature columns are loaded as float32, identifier columns remain strings.
    """
    header = pd.read_csv(path, nrows=0)
    selected_columns = list(usecols) if usecols is not None else list(header.columns)
    selected_columns = [column for column in header.columns if column in selected_columns]
    dtype_map = {}
    for column in selected_columns:
        if column == key_column:
            dtype_map[column] = "string"
        else:
            dtype_map[column] = "float32"

    chunks = pd.read_csv(
        path,
        dtype=dtype_map,
        usecols=selected_columns,
        low_memory=True,
        chunksize=chunksize,
    )
    return _sampled_concat_from_chunks(chunks, sample_size=sample_size, random_state=random_state)


def read_cluster_csv_optimized(
    path: str | Path,
    sample_size: Optional[int] = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Reads lightweight user_clusters.csv with explicit compact dtypes.
    """
    chunks = pd.read_csv(
        path,
        dtype={
            "party_rk": "string",
            "cluster": "Int16",
        },
        low_memory=True,
        chunksize=250_000,
    )
    return _sampled_concat_from_chunks(chunks, sample_size=sample_size, random_state=random_state)
