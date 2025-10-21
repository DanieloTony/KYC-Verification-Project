from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.services.kyc_service import KYCService
from sqlalchemy.orm import Session
from app.core.db import SessionLocal
from app.services.repository import VerificationRepository

router = APIRouter()
service = KYCService()

class VerifyRequest(BaseModel):
    aadhaar_image_path: str
    pan_image_path: str
    selfie_image_path: str

@router.post("/verify")
def verify_kyc(payload: VerifyRequest):
    try:
        result = service.verify_kyc(
            aadhaar_image_path=payload.aadhaar_image_path,
            pan_image_path=payload.pan_image_path,
            selfie_image_path=payload.selfie_image_path,
        )
        # Persist result
        db: Session = SessionLocal()
        try:
            repo = VerificationRepository(db)
            entity = repo.create(
                aadhaar_name=(result["aadhaar"].get("name") if result.get("aadhaar") else None),
                pan_name=(result["pan"].get("name") if result.get("pan") else None),
                aadhaar_number=(result["aadhaar"].get("aadhaar_number") if result.get("aadhaar") else None),
                pan_number=(result["pan"].get("pan_number") if result.get("pan") else None),
                aadhaar_dob=(result["aadhaar"].get("dob_or_yob") if result.get("aadhaar") else None),
                pan_dob=(result["pan"].get("dob") if result.get("pan") else None),
                dob_match=result.get("dob_match", False),
                face_similarity=result.get("face_similarity"),
                face_match=result.get("face_match", False),
                aadhaar_image_path=result.get("aadhaar_image_path"),
                pan_image_path=result.get("pan_image_path"),
                selfie_image_path=result.get("selfie_image_path"),
            )
            return {"id": entity.id, **result}
        finally:
            db.close()
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")


@router.get("/verifications")
def list_verifications(limit: int = 50):
    db: Session = SessionLocal()
    try:
        repo = VerificationRepository(db)
        items = repo.list(limit=limit)
        return [
            {
                "id": it.id,
                "aadhaar_name": it.aadhaar_name,
                "pan_name": it.pan_name,
                "aadhaar_number": it.aadhaar_number,
                "pan_number": it.pan_number,
                "dob_match": it.dob_match,
                "face_similarity": it.face_similarity,
                "face_match": it.face_match,
                "created_at": it.created_at.isoformat(),
            }
            for it in items
        ]
    finally:
        db.close()
