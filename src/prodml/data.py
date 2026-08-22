import pandas as pd

from prodml.config import settings


def load_data(path: str | None = None) -> pd.DataFrame:
    """Load raw trip data and compute a cleaned duration target."""
    path = path or settings.data_path
    df = pd.read_parquet(path)

    df["duration"] = (
        df["lpep_dropoff_datetime"] - df["lpep_pickup_datetime"]
    ).dt.total_seconds() / 60

    df = df[
        (df["duration"] >= settings.min_duration)
        & (df["duration"] <= settings.max_duration)
    ]

    return df
