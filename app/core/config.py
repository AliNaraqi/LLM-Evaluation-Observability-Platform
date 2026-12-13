from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    evaluation_judge_provider: str = "openai"
    evaluation_judge_model: str | None = None
    evaluation_judge_api_key: str | None = None
    mlflow_tracking_uri: str = ""
    mlflow_experiment: str = "rag-reliability"
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"
    langchain_tracing_v2: bool = False
    langchain_api_key: str | None = None
    langchain_project: str = "rag-reliability"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
