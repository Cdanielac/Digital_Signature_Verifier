import os
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv()  # Carga las variables del archivo .env

class Settings(BaseSettings):
    PROJECT_NAME: str = os.getenv("PROJECT_NAME")
    MONGO_URL: str = os.getenv("MONGO_URL")
    DB_NAME: str = os.getenv("DB_NAME")
    JWT_SECRET: str = os.getenv("JWT_SECRET")
    JWT_ALGORITHM: str = os.getenv("JWT_ALGORITHM")
    JWT_EXPIRATION_MINUTES: int = os.getenv("JWT_EXPIRATION_MINUTES")

settings = Settings()
