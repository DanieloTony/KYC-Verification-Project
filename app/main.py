from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Request
from sqlalchemy.orm import Session
import time
import os
from sqlalchemy.exc import OperationalError
from app.core.db import engine, Base
from app.routers import kyc, files

app = FastAPI(title="KYC Verification API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

app.include_router(files.router, prefix="/files", tags=["files"]) 
app.include_router(kyc.router, prefix="/kyc", tags=["kyc"]) 

@app.get("/")
def root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.on_event("startup")
def on_startup():
    # Ensure DB is reachable (for MySQL in containers) and create tables
    max_attempts = int(os.getenv("DB_STARTUP_MAX_ATTEMPTS", "20"))
    delay_seconds = float(os.getenv("DB_STARTUP_DELAY_SECONDS", "1.5"))
    attempts = 0
    while attempts < max_attempts:
        try:
            with engine.connect() as conn:
                # Use SQLAlchemy 2.0 API to run a simple connectivity check
                conn.exec_driver_sql("SELECT 1")
            break
        except OperationalError:
            attempts += 1
            time.sleep(delay_seconds)
    Base.metadata.create_all(bind=engine)
