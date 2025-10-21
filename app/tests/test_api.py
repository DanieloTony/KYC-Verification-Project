from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_root_page():
    res = client.get("/")
    assert res.status_code == 200


def test_upload_missing_file():
    res = client.post("/files/upload", files={})
    assert res.status_code in (400, 422)
