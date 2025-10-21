from pathlib import Path
from typing import Dict, Any

class KYCService:
    def __init__(self) -> None:
        # Lazy initialize heavy models on first use
        self._face_app = None

    def _get_face_app(self):
        # Lazy import to avoid heavy deps at import time
        from insightface.app import FaceAnalysis
        if self._face_app is None:
            app = FaceAnalysis(name='buffalo_l')
            # Use CPU by default; set to 0 if GPU is available
            app.prepare(ctx_id=-1)
            self._face_app = app
        return self._face_app

    def _read_image(self, path: str):
        import cv2
        image_path = Path(path)
        if not image_path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Unable to read image: {path}")
        return image

    def _preprocess_image(self, image):
        import cv2
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 11, 17, 17)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh

    def _aadhaar_parse(self, text: str) -> Dict[str, Any]:
        import re
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        aadhaar_number_match = re.search(r'\d{4}\s\d{4}\s\d{4}', text)
        aadhaar_number = aadhaar_number_match.group() if aadhaar_number_match else None
        dob_match = re.search(r'(DOB|YOB)[:\s]*([\d]{2}[-/][\d]{2}[-/][\d]{4}|\d{4})', text, re.IGNORECASE)
        dob = dob_match.group(2) if dob_match else None
        gender_match = re.search(r'\b(Male|Female|Others)\b', text, re.IGNORECASE)
        gender = gender_match.group() if gender_match else None
        name = None
        dob_line_index = -1
        for idx, line in enumerate(lines):
            if 'dob' in line.lower() or 'yob' in line.lower():
                dob_line_index = idx
                break
        if dob_line_index > 0:
            candidate = lines[dob_line_index - 1]
            if re.match(r'^[A-Za-z ]{3,}$', candidate) and not any(w in candidate.lower() for w in ['government', 'india']):
                name = candidate.strip()
        if name is None:
            for line in lines[:5]:
                if re.match(r'^[A-Z][a-z]+(?: [A-Z][a-z]+)+$', line):
                    name = line.strip()
                    break
        return {"name": name, "dob_or_yob": dob, "gender": gender, "aadhaar_number": aadhaar_number}

    def _pan_parse(self, text: str) -> Dict[str, Any]:
        import re
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        pan_number_match = re.search(r'[A-Z]{5}[0-9]{4}[A-Z]', text)
        pan_number = pan_number_match.group() if pan_number_match else None
        dob_match = re.search(r'\d{2}/\d{2}/\d{4}', text)
        dob = dob_match.group() if dob_match else None
        name = None
        for line in lines:
            if re.match(r'^[A-Z][a-z]+(?: [A-Z][a-z]+)+$', line):
                name = line.strip()
                break
        return {"name": name, "dob": dob, "pan_number": pan_number}

    def _ocr_text(self, image) -> str:
        import pytesseract
        preprocessed = self._preprocess_image(image)
        config = r'--oem 3 --psm 6'
        return pytesseract.image_to_string(preprocessed, config=config)

    def _get_face_embedding(self, bgr_image):
        import cv2
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        faces = self._get_face_app().get(rgb)
        if len(faces) == 0:
            return None
        return faces[0].embedding

    def _cosine_similarity(self, emb1, emb2) -> float:
        import numpy as np
        dot_product = float(np.dot(emb1, emb2))
        norm1 = float(np.linalg.norm(emb1))
        norm2 = float(np.linalg.norm(emb2))
        if norm1 == 0.0 or norm2 == 0.0:
            return 0.0
        return dot_product / (norm1 * norm2)

    def verify_kyc(self, aadhaar_image_path: str, pan_image_path: str, selfie_image_path: str) -> Dict[str, Any]:
        aadhaar_img = self._read_image(aadhaar_image_path)
        pan_img = self._read_image(pan_image_path)
        selfie_img = self._read_image(selfie_image_path)

        aadhaar_text = self._ocr_text(aadhaar_img)
        pan_text = self._ocr_text(pan_img)

        aadhaar_details = self._aadhaar_parse(aadhaar_text)
        pan_details = self._pan_parse(pan_text)

        aadhaar_dob = (aadhaar_details.get("dob_or_yob") or "").replace('-', '/').replace(' ', '')
        pan_dob = (pan_details.get("dob") or "").replace(' ', '')
        dob_match = aadhaar_dob in pan_dob or pan_dob in aadhaar_dob

        aadhaar_face_emb = self._get_face_embedding(aadhaar_img)
        selfie_face_emb = self._get_face_embedding(selfie_img)
        face_similarity = None
        face_match = False
        if aadhaar_face_emb is not None and selfie_face_emb is not None:
            face_similarity = self._cosine_similarity(aadhaar_face_emb, selfie_face_emb)
            face_match = face_similarity > 0.4

        return {
            "aadhaar": aadhaar_details,
            "pan": pan_details,
            "dob_match": dob_match,
            "face_similarity": face_similarity,
            "face_match": face_match,
            "aadhaar_image_path": aadhaar_image_path,
            "pan_image_path": pan_image_path,
            "selfie_image_path": selfie_image_path,
        }
