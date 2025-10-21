from sqlalchemy import Integer, String, Float, Boolean, DateTime
from sqlalchemy.orm import Mapped, mapped_column
from datetime import datetime
from app.core.db import Base

class Verification(Base):
    __tablename__ = "verifications"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    aadhaar_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    pan_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    aadhaar_number: Mapped[str | None] = mapped_column(String(32), nullable=True)
    pan_number: Mapped[str | None] = mapped_column(String(16), nullable=True)
    aadhaar_dob: Mapped[str | None] = mapped_column(String(32), nullable=True)
    pan_dob: Mapped[str | None] = mapped_column(String(32), nullable=True)

    dob_match: Mapped[bool] = mapped_column(Boolean, default=False)
    face_similarity: Mapped[float | None] = mapped_column(Float, nullable=True)
    face_match: Mapped[bool] = mapped_column(Boolean, default=False)

    aadhaar_image_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    pan_image_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    selfie_image_path: Mapped[str | None] = mapped_column(String(512), nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
