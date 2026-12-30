"""Rally export: cut accuracy, keyframe alignment, packaging, cancellation and API behaviour."""
import json
import subprocess
import threading
import time
import zipfile
from pathlib import Path

import pytest


def make_video(path: Path, seconds: int = 6) -> None:
    """Synthetic clip with keyframes exactly every second (GOP 30 at 30 fps, no scene cuts)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=30",
         "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
         "-t", str(seconds), "-c:v", "libx264", "-g", "30", "-keyint_min", "30", "-sc_threshold", "0",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)],
        check=True,
    )


def frame_count(path: Path) -> int:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return int(result.stdout.strip())


def first_and_last_pts(path: Path) -> tuple[float, float]:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    stamps = sorted(float(line.strip().rstrip(",")) for line in result.stdout.splitlines() if line.strip())
    return stamps[0], stamps[-1]


@pytest.fixture(scope="module")
def clip(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("clip") / "original.mp4"
    make_video(path)
    return path


def seeded_store(root: Path, clip: Path, rallies: list[tuple[float, float]]) -> "object":
    from engine.store import Store
    store = Store(root)
    source = root / "videos" / "v1" / "original.mp4"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(clip.read_bytes())
    store.execute(
        """INSERT INTO videos(id,original_name,source_path,sha256,duration,width,height,codec,
           pixel_format,average_fps,r_frame_rate,metadata_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("v1", "match clip.mp4", "videos/v1/original.mp4", "abc", 6.0, 160, 120, "h264", "yuv420p", 30, "30/1",
         json.dumps({"format": {"start_time": "0.000000"}, "streams": []}), time.time()),
    )
    store.execute(
        """INSERT INTO jobs(id,video_id,status,stage,progress,message,config_json,created_at,updated_at)
           VALUES('j1','v1','completed','complete',1,'done','{}',1,1)"""
    )
    store.set_rallies("j1", [{
        "id": f"r{index + 1}", "index": index, "start_ts": start, "end_ts": end, "pose_start_ts": start,
        "pose_end_ts": end, "confidence": .5, "boundary_confidence": .25, "evidence": {}, "pose_status": "completed",
    } for index, (start, end) in enumerate(rallies)])
    return store


def test_progress_time_parser_and_keyframe_alignment():
    from engine.export import align_to_keyframe, parse_progress_time, safe_stem
    assert parse_progress_time("00:00:03.520000") == pytest.approx(3.52)
    assert parse_progress_time("01:02:03.5") == pytest.approx(3723.5)
    assert parse_progress_time("12.5") == pytest.approx(12.5)
    assert parse_progress_time("garbage") == 0.0
    keyframes = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert align_to_keyframe(1.2, keyframes) == 1.0
    assert align_to_keyframe(2.0, keyframes) == 2.0
    assert align_to_keyframe(0.2, keyframes) == 0.0
    assert align_to_keyframe(5.5, keyframes) == 5.0
    assert safe_stem("my match (1).MP4") == "my_match_1"
    assert safe_stem("...") == "video"


def test_keyframe_times_match_gop(clip: Path):
    from engine.export import keyframe_times
    assert keyframe_times(clip) == pytest.approx([0, 1, 2, 3, 4, 5])


def test_accurate_merged_export_is_frame_exact(tmp_path: Path, clip: Path):
    from engine.export import ExportRunner
    store = seeded_store(tmp_path, clip, [(1.2, 2.4), (3.5, 5.0)])
    store.create_export("e-accurate", "j1", "v1", "merged", "accurate", ["r1", "r2"])
    ExportRunner(store, tmp_path).run("e-accurate")
    done = store.export("e-accurate")
    assert done["status"] == "completed", done["error"]
    assert done["progress"] == 1
    output = tmp_path / done["output_path"]
    assert output.exists() and done["filename"] == "match_clip_2-rally_merged_accurate.mp4"
    assert done["output_size"] == output.stat().st_size
    assert done["sha256"] == __import__("hashlib").sha256(output.read_bytes()).hexdigest()
    assert done["output_duration"] == pytest.approx(2.7, abs=0.05)
    assert frame_count(output) == 81  # 36 frames (1.2–2.4 s) + 45 frames (3.5–5.0 s)
    assert [(s["exported_start_ts"], s["exported_end_ts"]) for s in done["intervals"]] == [
        (pytest.approx(1.2), pytest.approx(2.4, abs=0.05)),
        (pytest.approx(3.5), pytest.approx(5.0, abs=0.05)),
    ]
    assert [s["file"] for s in done["intervals"]] == [None, None]
    manifest = json.loads((output.parent / "manifest.json").read_text())
    assert manifest["video"]["id"] == "v1" and manifest["export"]["sha256"] == done["sha256"]
    assert [r["index"] for r in manifest["rallies"]] == [0, 1]
    assert not list(output.parent.glob("*.tmp.*"))


def test_fast_export_starts_on_keyframes_and_contains_the_rally(tmp_path: Path, clip: Path):
    from engine.export import ExportRunner
    store = seeded_store(tmp_path, clip, [(1.2, 2.4), (3.5, 5.0)])
    store.create_export("e-fast", "j1", "v1", "individual", "fast", ["r1", "r2"])
    ExportRunner(store, tmp_path).run("e-fast")
    done = store.export("e-fast")
    assert done["status"] == "completed", done["error"]
    first, second = done["intervals"]
    assert first["exported_start_ts"] == pytest.approx(1.0)
    assert second["exported_start_ts"] == pytest.approx(3.0)
    # Stream copy ends on decode timestamps, so it may overshoot by the B-frame reorder depth (5 frames).
    for segment, requested_end in ((first, 2.4), (second, 5.0)):
        assert requested_end <= segment["exported_end_ts"] <= requested_end + 0.25
    assert done["output_duration"] == pytest.approx(
        sum(s["exported_end_ts"] - s["exported_start_ts"] for s in done["intervals"])
    )
    output = tmp_path / done["output_path"]
    assert done["filename"] == "match_clip_2-rally_individual_fast.zip" and output.suffix == ".zip"
    with zipfile.ZipFile(output) as archive:
        assert sorted(archive.namelist()) == ["manifest.json", "rally_01_1.20-2.40.mp4", "rally_02_3.50-5.00.mp4"]
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["export"]["sha256"] is None
        assert [r["file"] for r in manifest["rallies"]] == ["rally_01_1.20-2.40.mp4", "rally_02_3.50-5.00.mp4"]
        assert manifest["rallies"][0]["requested_start_ts"] == pytest.approx(1.2)
        assert manifest["rallies"][0]["exported_start_ts"] == pytest.approx(1.0)
        assert "keyframe" in " ".join(manifest["notes"])
        archive.extract("rally_01_1.20-2.40.mp4", tmp_path / "unpacked")
        start, last = first_and_last_pts(tmp_path / "unpacked" / "rally_01_1.20-2.40.mp4")
        assert start < 0.1 and last - start >= 1.4


def test_stream_copy_keeps_audio_and_video_in_sync(tmp_path: Path):
    """A burst tone coinciding with the keyframe must stay aligned with the first exported frame."""
    import numpy as np
    from engine.export import ExportRunner
    clip = tmp_path / "bursts.mp4"
    clip.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=30",
         "-f", "lavfi", "-i", "aevalsrc=0.9*sin(2*PI*1000*t)*lt(mod(t\\,0.5)\\,0.005):s=48000",
         "-t", "4", "-c:v", "libx264", "-g", "30", "-keyint_min", "30", "-sc_threshold", "0",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(clip)],
        check=True,
    )
    store = seeded_store(tmp_path, clip, [(1.2, 2.4)])
    store.create_export("e-sync", "j1", "v1", "merged", "fast", ["r1"])
    ExportRunner(store, tmp_path).run("e-sync")
    done = store.export("e-sync")
    assert done["status"] == "completed", done["error"]
    output = tmp_path / done["output_path"]
    starts = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,start_time", "-of", "json", str(output)],
        capture_output=True, text=True, check=True,
    )
    video_start = next(float(s["start_time"]) for s in json.loads(starts.stdout)["streams"] if s["codec_type"] == "video")
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(output), "-f", "f32le", "-ac", "1", "-ar", "48000", "-"],
        capture_output=True, check=True,
    ).stdout
    samples = np.frombuffer(raw, dtype="<f4").astype(float)
    envelope = np.convolve(np.abs(samples), np.ones(48) / 48, mode="same")
    onsets = np.flatnonzero((envelope[1:] > 0.05) & (envelope[:-1] <= 0.05)) + 1
    assert len(onsets) >= 2
    # The first burst in the cut is the source burst at 1.0 s, i.e. the first exported frame.
    assert onsets[0] / 48000 == pytest.approx(video_start, abs=0.01)
    assert onsets[1] - onsets[0] == pytest.approx(24000, abs=200)


def test_cancelled_and_failed_exports_are_recorded(tmp_path: Path, clip: Path):
    from engine.export import ExportRunner
    store = seeded_store(tmp_path, clip, [(1.2, 2.4)])
    runner = ExportRunner(store, tmp_path)
    store.create_export("e-cancel", "j1", "v1", "merged", "accurate", ["r1"])
    event = threading.Event()
    event.set()
    runner.cancel_events["e-cancel"] = event
    runner.run("e-cancel")
    cancelled = store.export("e-cancel")
    assert cancelled["status"] == "cancelled" and cancelled["output_path"] is None
    assert runner.cancel_events == {} and runner._processes == {}

    store.create_export("e-fail", "j1", "v1", "merged", "accurate", ["r1"])
    (tmp_path / "videos" / "v1" / "original.mp4").unlink()
    runner.run("e-fail")
    failed = store.export("e-fail")
    assert failed["status"] == "failed"
    assert "unavailable" in failed["error"]


def test_export_api_selection_tickets_and_staleness(tmp_path: Path, clip: Path):
    import os
    from fastapi.testclient import TestClient
    from engine.export import ExportRunner
    from engine.main import create_app
    from engine.store import Store
    os.environ["SHUTTLESTANCE_DATA_DIR"] = str(tmp_path)
    seeded_store(tmp_path, clip, [(1.2, 2.4), (3.5, 5.0)])
    app = create_app()
    client = TestClient(app)
    token = (tmp_path / ".local" / "engine-token").read_text()
    headers = {"Authorization": f"Bearer {token}"}
    assert client.post("/api/jobs/j1/exports", json={}).status_code == 401
    assert client.post("/api/jobs/j1/exports", json={"rally_ids": ["nope"]}, headers=headers).status_code == 400
    assert client.patch("/api/jobs/j1/rallies/r2", json={"included": False}, headers=headers).json()["rally"]["included"] is False
    created = client.post("/api/jobs/j1/exports", json={"mode": "individual", "quality": "fast"}, headers=headers)
    assert created.status_code == 202 and created.json()["export"]["rally_ids"] == ["r1"]
    assert client.post("/api/jobs/j1/exports", json={}, headers=headers).status_code == 409
    job = client.get("/api/jobs/j1", headers=headers).json()["job"]
    # Inclusion never re-queues pose work: status and attempt are untouched by the toggle above.
    assert job["status"] == "completed" and job["attempt"] == 1 and job["stage"] == "complete"
    runner = ExportRunner(Store(tmp_path), tmp_path)
    runner.run(created.json()["export"]["id"])
    runner.store.close()

    listed = client.get("/api/jobs/j1/exports", headers=headers).json()["exports"]
    assert len(listed) == 1 and listed[0]["status"] == "completed" and listed[0]["stale"] is False
    export_id = listed[0]["id"]
    ticket = client.post(f"/api/exports/{export_id}/ticket", headers=headers).json()["ticket"]
    download = client.get(f"/api/exports/{export_id}/download", params={"ticket": ticket})
    assert download.status_code == 200 and len(download.content) == listed[0]["output_size"]
    assert "attachment" in download.headers["content-disposition"]
    assert client.get(f"/api/exports/{export_id}/download", params={"ticket": "forged"}).status_code == 401
    assert client.get(f"/api/exports/{export_id}/download").status_code == 401

    client.patch("/api/jobs/j1/rallies/r1", json={"included": False}, headers=headers)
    assert client.post("/api/jobs/j1/exports", json={}, headers=headers).status_code == 400
    client.patch("/api/jobs/j1/rallies/r1", json={"start_ts": 1.3}, headers=headers)
    assert client.get("/api/jobs/j1/exports", headers=headers).json()["exports"][0]["stale"] is True
    assert client.post("/api/jobs/j1/exports", json={}, headers=headers).status_code == 409

    assert client.delete(f"/api/exports/{export_id}", headers=headers).status_code == 200
    assert client.get(f"/api/exports/{export_id}", headers=headers).status_code == 404
    assert not (tmp_path / "exports" / export_id).exists()

    store = Store(tmp_path)
    store.create_export("e-resume", "j1", "v1", "merged", "accurate", ["r1"])
    store.update_export("e-resume", status="cancelled")
    assert client.post("/api/exports/e-resume/cancel", headers=headers).json()["export"]["status"] == "cancelled"
    assert client.post("/api/exports/e-resume/resume", headers=headers).json()["export"]["status"] == "queued"
    assert client.post("/api/exports/e-resume/cancel", headers=headers).json()["export"]["status"] == "cancelled"
    assert client.delete("/api/exports/e-resume", headers=headers).status_code == 200
    store.close()

    store = Store(tmp_path)
    store.execute("UPDATE jobs SET status='completed' WHERE id='j1'")
    store.close()
    other = Store(tmp_path)
    other.create_export("e-keep", "j1", "v1", "merged", "accurate", ["r1"])
    other.close()
    assert client.delete("/api/videos/v1", headers=headers).status_code == 409  # export still active
    store = Store(tmp_path)
    store.update_export("e-keep", status="completed")
    store.close()
    assert client.delete("/api/videos/v1", headers=headers).status_code == 200
    check = Store(tmp_path)
    assert check.exports_for_video("v1") == [] and check.job("j1") is None
    assert not (tmp_path / "exports" / "e-keep").exists()
    check.close()
