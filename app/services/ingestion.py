from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd


SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".parquet", ".json", ".jsonl"}


class UnsupportedDatasetError(ValueError):
    pass


def load_dataframe(filename: str, content: bytes) -> pd.DataFrame:
    suffix = Path(filename).suffix.lower()
    buffer = BytesIO(content)

    if suffix == ".csv":
        return pd.read_csv(buffer)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(buffer)
    if suffix == ".parquet":
        return pd.read_parquet(buffer)
    if suffix == ".json":
        return pd.read_json(buffer)
    if suffix == ".jsonl":
        return pd.read_json(buffer, lines=True)

    supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
    raise UnsupportedDatasetError(f"Unsupported file type '{suffix}'. Supported: {supported}.")


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(column).strip() for column in df.columns]
    return df
