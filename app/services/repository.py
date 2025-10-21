from typing import Optional
from sqlalchemy.orm import Session
from app.models.verification import Verification

class VerificationRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def create(self, **fields) -> Verification:
        entity = Verification(**fields)
        self.db.add(entity)
        self.db.commit()
        self.db.refresh(entity)
        return entity

    def get(self, verification_id: int) -> Optional[Verification]:
        return self.db.get(Verification, verification_id)

    def list(self, limit: int = 50) -> list[Verification]:
        return self.db.query(Verification).order_by(Verification.id.desc()).limit(limit).all()
