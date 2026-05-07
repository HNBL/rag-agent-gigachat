from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    cloudru_api_key: str
    cloudru_base_url: str
    cloudru_model: str
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "airline_docs"
    airline_api_url: str = ""
    airline_api_key: str = ""
    app_host: str = "0.0.0.0"
    app_port: int = 8000

    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False, extra="ignore")


settings = Settings()
