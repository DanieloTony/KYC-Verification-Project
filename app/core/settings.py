from pydantic import BaseSettings
from pathlib import Path

class Settings(BaseSettings):
    storage_dir: str = str(Path("storage").absolute())

settings = Settings()