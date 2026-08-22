import pickle

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from prodml.config import settings
from prodml.data import load_data
from prodml.features import add_features, split_data, to_dicts


def train() -> dict:
    """Train the model end-to-end and persist it. Returns metrics."""
    df = load_data()
    df = add_features(df)
    df_train, df_val = split_data(df)

    train_dicts = to_dicts(df_train)
    val_dicts = to_dicts(df_val)

    dv = DictVectorizer()
    X_train = dv.fit_transform(train_dicts)
    X_val = dv.transform(val_dicts)

    y_train = df_train["duration"].values
    y_val = df_val["duration"].values

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    mae = mean_absolute_error(y_val, y_pred)
    rmse = root_mean_squared_error(y_val, y_pred)

    with open(settings.model_path, "wb") as f_out:
        pickle.dump((dv, model), f_out)

    return {"mae": mae, "rmse": rmse}


def main() -> None:
    metrics = train()
    print(f"MAE: {metrics['mae']:.3f}")
    print(f"RMSE: {metrics['rmse']:.3f}")


if __name__ == "__main__":
    main()
