import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, DeclarativeBase
from pathlib import Path

DB_PATH = Path("kyc.db").absolute()
SQLITE_URL = f"sqlite:///{DB_PATH}"

# Allow overriding via env for MySQL or others, e.g.:
# mysql+pymysql://user:password@host:3306/database
DATABASE_URL = os.getenv("DATABASE_URL")

# Optional pool settings
POOL_SIZE = int(os.getenv("DB_POOL_SIZE", "5"))
MAX_OVERFLOW = int(os.getenv("DB_MAX_OVERFLOW", "10"))
POOL_RECYCLE = int(os.getenv("DB_POOL_RECYCLE", "280"))
ECHO = os.getenv("DB_ECHO", "0") == "1"

if DATABASE_URL:
    # Non-SQLite (e.g., MySQL)
    engine = create_engine(
        DATABASE_URL,
        pool_pre_ping=True,
        pool_size=POOL_SIZE,
        max_overflow=MAX_OVERFLOW,
        pool_recycle=POOL_RECYCLE,
        echo=ECHO,
        future=True,
    )
else:
    # Default to local SQLite for dev/tests
    engine = create_engine(
        SQLITE_URL,
        connect_args={"check_same_thread": False},
        echo=ECHO,
        future=True,
    )

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)

class Base(DeclarativeBase):
    pass
