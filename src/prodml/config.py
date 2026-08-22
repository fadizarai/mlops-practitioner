from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    data_path: str = "data/green_tripdata_2026-01.parquet"
    model_path: str = "models/model.pkl"
    categorical: list[str] = ["PU_DO"]
    numerical: list[str] = ["trip_distance"]
    min_duration: float = 1.0
    max_duration: float = 60.0
    random_state: int = 42
    test_size: float = 0.2


settings = Settings()
