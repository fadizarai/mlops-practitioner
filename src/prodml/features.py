import pandas as pd
from sklearn.model_selection import train_test_split

from prodml.config import settings


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer the PU_DO categorical feature."""
    df = df.copy()
    df["PU_DO"] = df["PULocationID"].astype(str) + "_" + df["DOLocationID"].astype(str)
    return df


def split_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into train/validation sets."""
    df_train, df_val = train_test_split(
        df, test_size=settings.test_size, random_state=settings.random_state
    )
    return df_train, df_val


def to_dicts(df: pd.DataFrame) -> list[dict]:
    """Convert selected feature columns into a list of dicts for DictVectorizer."""
    cols = settings.categorical + settings.numerical
    return df[cols].to_dict(orient="records")
