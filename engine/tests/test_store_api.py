import os
import time
from pathlib import Path


def test_store_persistence_and_job_recovery(tmp_path: Path):
    from engine.store import Store
    store = Store(tmp_path)
    store.execute(
        """INSERT INTO videos(id,original_name,source_path,sha256,duration,width,height,codec,
           pixel_format,average_fps,r_frame_rate,metadata_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("persistent-id", "match.mov", "videos/persistent-id/original.mov", "abc", 2.5, 640, 480,
         "h264", "yuv420p", 30, "30/1", "{}", time.time()),
    )
    store.execute(
        """INSERT INTO jobs(id,video_id,status,stage,progress,message,config_json,created_at,updated_at)
           VALUES('job-1','persistent-id','running','pose',.5,'working','{}',1,1)"""
    )
    store.close()
    reopened = Store(tmp_path)
    assert reopened.video("persistent-id")["original_name"] == "match.mov"
    reopened.recover_interrupted_jobs()
    assert reopened.job("job-1")["status"] == "queued"
    reopened.close()


def test_rally_correction_preserves_original_and_invalidates_only_affected_pose(tmp_path: Path):
    import os
    os.environ["SHUTTLESTANCE_DATA_DIR"] = str(tmp_path)
    from fastapi.testclient import TestClient
    from engine.store import Store
    from engine.main import create_app

    store = Store(tmp_path)
    store.execute(
        """INSERT INTO videos(id,original_name,source_path,sha256,duration,width,height,codec,
           pixel_format,average_fps,r_frame_rate,metadata_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("v1", "match.mp4", "videos/v1/original.mp4", "abc", 10, 640, 480, "h264", "yuv420p", 30, "30/1", "{}", 1),
    )
    store.execute(
        """INSERT INTO jobs(id,video_id,status,stage,progress,message,config_json,created_at,updated_at)
           VALUES('j1','v1','completed','complete',1,'done','{}',1,1)"""
    )
    store.set_rallies("j1", [{
        "id": "r1", "index": 0, "start_ts": 2, "end_ts": 5, "pose_start_ts": 1, "pose_end_ts": 6,
        "confidence": .5, "boundary_confidence": .25, "evidence": {}, "pose_status": "completed",
    }])
    pose_file = tmp_path / "jobs" / "j1" / "pose_r1.npz"
    pose_file.parent.mkdir(parents=True)
    pose_file.write_bytes(b"old checkpoint")
    store.close()
    app = create_app()
    client = TestClient(app)
    token = (tmp_path / ".local" / "engine-token").read_text()
    headers = {"Authorization": f"Bearer {token}"}
    invalid = client.patch("/api/jobs/j1/rallies/r1", json={"start_ts": 6, "end_ts": 5}, headers=headers)
    assert invalid.status_code == 400
    response = client.patch("/api/jobs/j1/rallies/r1", json={"start_ts": 2.5, "end_ts": 4.5}, headers=headers)
    assert response.status_code == 200
    rally = response.json()["rally"]
    assert rally["review_status"] == "corrected"
    assert rally["original_start_ts"] == 2 and rally["original_end_ts"] == 5
    assert rally["pose_start_ts"] == 1.5 and rally["pose_end_ts"] == 5.5
    assert response.json()["job"]["status"] == "queued"
    assert not pose_file.exists()


def test_api_health_auth_and_origin_pairing(tmp_path: Path):
    os.environ["SHUTTLESTANCE_DATA_DIR"] = str(tmp_path)
    from fastapi.testclient import TestClient
    from engine.main import create_app
    app = create_app()
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/videos").status_code == 401
        assert client.post("/api/pair", json={"code": "WRONG"}, headers={"Origin": "http://localhost:3000"}).status_code == 401
        assert client.post("/api/pair", json={"code": "WRONG"}, headers={"Origin": "https://evil.example"}).status_code == 403
        code = (tmp_path / ".local" / "pairing-code").read_text()
        paired = client.post("/api/pair", json={"code": code}, headers={"Origin": "http://localhost:3000"})
        assert paired.status_code == 200
        assert client.get("/api/videos", headers={"Authorization": f"Bearer {paired.json()['token']}"}).status_code == 200
