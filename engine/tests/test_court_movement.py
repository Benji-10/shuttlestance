"""Court calibration and movement statistics."""
import os
from pathlib import Path

import numpy as np
import pytest


def camera_transform():
    """A plausible elevated camera: court metres → normalised image coordinates (projective).

    The four back-line corners sit on a trapezoid (near side wide, far side narrow), so every
    court point lands inside the frame.
    """
    import cv2
    court = np.array([[0.0, 0.0], [6.10, 0.0], [6.10, 13.40], [0.0, 13.40]], dtype=np.float64)
    image = np.array([[0.10, 0.90], [0.90, 0.90], [0.70, 0.20], [0.30, 0.20]], dtype=np.float64)
    return cv2.findHomography(court, image, 0)[0]


def to_image(court_xy):
    h = camera_transform()
    point = np.array([*court_xy, 1.0])
    image = h @ point
    return image[:2] / image[2]


def test_homography_recovers_a_known_camera_mapping():
    from engine.court import REFERENCE_POINTS, court_overlay, fit_homography, project_to_court
    refs = ["back_left_a", "back_right_a", "back_left_b", "back_right_b", "short_centre_a", "short_centre_b"]
    points = []
    for ref in refs:
        x, y = to_image(REFERENCE_POINTS[ref])
        points.append({"ref": ref, "x": float(x), "y": float(y)})
    fit = fit_homography(points)
    assert fit["point_count"] == 6
    assert fit["rms_residual_m"] == pytest.approx(0.0, abs=1e-5)
    # A held-out court point (the net centre) must map back to where the camera put it.
    centre_image = to_image((3.05, 6.70))
    recovered = project_to_court(fit["homography"], np.array([centre_image]))[0]
    assert recovered == pytest.approx([3.05, 6.70], abs=1e-4)
    overlay = court_overlay(fit["inverse"])
    assert len(overlay) == 10  # 9 painted lines + the net line
    assert all(0.0 - 1e-6 <= x <= 1.0 + 1e-6 and 0.0 - 1e-6 <= y <= 1.0 + 1e-6 for line in overlay for x, y in line)


def test_calibration_reports_residuals_and_rejects_bad_input():
    from engine.court import CalibrationError, REFERENCE_POINTS, fit_homography
    refs = ["back_left_a", "back_right_a", "back_left_b", "back_right_b", "short_left_a", "short_right_a"]
    points = [{"ref": ref, "x": float(to_image(REFERENCE_POINTS[ref])[0]), "y": float(to_image(REFERENCE_POINTS[ref])[1])}
              for ref in refs]
    points[4]["x"] += 0.02  # a 2 % of frame-width click error on one point
    fit = fit_homography(points)
    assert fit["rms_residual_m"] > 0.05 and fit["max_residual_m"] >= fit["rms_residual_m"]
    assert max(p["error_m"] for p in fit["points"]) == pytest.approx(fit["max_residual_m"])
    with pytest.raises(CalibrationError, match="at least 4"):
        fit_homography(points[:3])
    with pytest.raises(CalibrationError, match="collinear"):
        fit_homography([{"ref": ref, "x": 0.2 + 0.1 * i, "y": 0.5} for i, ref in enumerate(refs[:4])])
    with pytest.raises(CalibrationError, match="Unknown"):
        fit_homography([{"ref": "middle_of_nowhere", "x": 0.1, "y": 0.1}, *points[:3]])
    with pytest.raises(CalibrationError, match="inside the frame"):
        fit_homography([{**p, "x": 1.5} for p in points[:4]])


def boxes_along_path(player_id, samples):
    """Boxes whose bottom-centre follows the given (x, y) normalised positions at the given times."""
    rows = []
    for t, (x, y) in samples:
        rows.append([t, player_id, x - 0.02, y - 0.2, x + 0.02, y, 0.9])
    return np.array(rows)


def test_movement_report_distance_gaps_and_zones():
    from engine.movement import movement_report
    # Image x → court x * 6.10, image y → court y * 13.40: a player walking 1 m per sample up the centre line.
    homography = [[6.10, 0.0, 0.0], [0.0, 13.40, 0.0], [0.0, 0.0, 1.0]]
    times = [0.0, 1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6, 8 / 6, 9 / 6, 10 / 6, 11 / 6]
    court_y = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 8.0, 9.0, 10.0, 11.0]
    jitter = [0.0, 0.001, -0.001, 0.0, 0.001, 0.0, -0.001, 0.0, 0.001, 0.0]
    samples = [(t, (3.05 / 6.10 + j, y / 13.40 + j)) for t, y, j in zip(times, court_y, jitter)]
    boxes = boxes_along_path(1, samples)
    report = movement_report(boxes, homography, [{"id": "r1", "index": 0, "start_ts": 0.0, "end_ts": 0.5}], 6.0, 0.0)
    player = report["players"][0]
    total = player["total"]
    assert total["distance_m"] == pytest.approx(8.0, abs=0.05)  # 8 one-metre steps; the 3 m jump is a gap
    assert total["unobserved_s"] == pytest.approx(0.5, abs=0.01)
    assert total["observed_s"] == pytest.approx(1.333, abs=0.01)
    assert total["mean_speed_mps"] == pytest.approx(6.0, abs=0.05)  # 1 m per 1/6 s sample
    assert total["peak_speed_mps"] == pytest.approx(6.0, abs=0.05)
    # Depths from the net: y=0 rear (≥5.94 m); y=1..4 and y=9..11 mid (1.98–5.94 m); y=5 and y=8 front.
    assert total["zone_fraction"]["rear"] == pytest.approx(0.1, abs=0.02)
    assert total["zone_fraction"]["mid"] == pytest.approx(0.7, abs=0.02)
    assert total["zone_fraction"]["front"] == pytest.approx(0.2, abs=0.02)
    assert total["zone_fraction"]["outside"] == 0.0
    rally = player["rallies"][0]
    assert rally["stats"]["distance_m"] == pytest.approx(3.0, abs=0.05)
    assert len(player["positions"]) == 10


def test_calibration_and_movement_api(tmp_path: Path):
    from fastapi.testclient import TestClient
    from engine.main import create_app
    from engine.store import Store
    os.environ["SHUTTLESTANCE_DATA_DIR"] = str(tmp_path)
    store = Store(tmp_path)
    store.execute(
        """INSERT INTO videos(id,original_name,source_path,sha256,duration,width,height,codec,
           pixel_format,average_fps,r_frame_rate,metadata_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("v1", "match.mp4", "videos/v1/original.mp4", "abc", 10.0, 640, 480, "h264", "yuv420p", 30, "30/1", "{}", 1),
    )
    store.execute(
        """INSERT INTO jobs(id,video_id,status,stage,progress,message,config_json,created_at,updated_at)
           VALUES('j1','v1','completed','complete',1,'done','{}',1,1)"""
    )
    store.set_rallies("j1", [{"id": "r1", "index": 0, "start_ts": 0, "end_ts": 2, "pose_start_ts": 0, "pose_end_ts": 2,
                              "confidence": .5, "boundary_confidence": .25, "evidence": {}, "pose_status": "completed"}])
    job_dir = tmp_path / "jobs" / "j1"
    job_dir.mkdir(parents=True)
    boxes = boxes_along_path(1, [(i / 6, (0.5 + 0.01 * i, 0.8)) for i in range(12)])
    np.savez_compressed(job_dir / "lightweight.npz", player_boxes=boxes, selected_track_ids=np.array([1], dtype=np.int32))
    store.close()
    app = create_app()
    client = TestClient(app)
    token = (tmp_path / ".local" / "engine-token").read_text()
    headers = {"Authorization": f"Bearer {token}"}
    # The hosted frontend is cross-origin: every method it calls must pass the CORS preflight
    # (the development proxy is same-origin and would not reveal a missing method).
    for method in ("GET", "POST", "PATCH", "PUT", "DELETE"):
        preflight = client.options("/api/videos/v1/calibration", headers={
            "Origin": "http://localhost:3000", "Access-Control-Request-Method": method,
            "Access-Control-Request-Headers": "authorization,content-type"})
        assert preflight.status_code == 200, method
        assert method in preflight.headers["access-control-allow-methods"]

    catalogue = client.get("/api/videos/v1/calibration", headers=headers).json()
    assert catalogue["calibration"] is None and len(catalogue["reference_points"]) == 16
    assert client.get("/api/jobs/j1/movement", headers=headers).status_code == 409
    too_few = client.put("/api/videos/v1/calibration", headers=headers,
                         json={"frame_ts": 1.0, "points": [{"ref": "back_left_a", "x": 0.1, "y": 0.9}]})
    assert too_few.status_code == 400 and "at least 4" in too_few.json()["detail"]
    assert client.put("/api/videos/v1/calibration", headers=headers, json={"frame_ts": 99.0, "points": [
        {"ref": "back_left_a", "x": 0.1, "y": 0.9}, {"ref": "back_right_a", "x": 0.9, "y": 0.9},
        {"ref": "back_left_b", "x": 0.3, "y": 0.2}, {"ref": "back_right_b", "x": 0.7, "y": 0.2}]}).status_code == 400
    from engine.court import REFERENCE_POINTS
    consistent = [{"ref": ref, "x": float(to_image(REFERENCE_POINTS[ref])[0]), "y": float(to_image(REFERENCE_POINTS[ref])[1])}
                  for ref in ("back_left_a", "back_right_a", "back_left_b", "back_right_b", "short_centre_a", "short_centre_b")]
    saved = client.put("/api/videos/v1/calibration", headers=headers, json={"frame_ts": 1.0, "points": consistent})
    assert saved.status_code == 200
    calibration = saved.json()["calibration"]
    assert calibration["point_count"] == 6 and calibration["rms_residual_m"] < 0.001
    # Hand-placed points that no court projection can satisfy are reported through a large residual.
    sloppy = client.put("/api/videos/v1/calibration", headers=headers, json={"frame_ts": 1.0, "points": [
        {"ref": "back_left_a", "x": 0.1, "y": 0.9}, {"ref": "back_right_a", "x": 0.9, "y": 0.9},
        {"ref": "back_left_b", "x": 0.3, "y": 0.2}, {"ref": "back_right_b", "x": 0.7, "y": 0.2},
        {"ref": "short_centre_a", "x": 0.5, "y": 0.75}, {"ref": "short_centre_b", "x": 0.5, "y": 0.3}]})
    assert sloppy.json()["calibration"]["rms_residual_m"] > 0.2
    client.put("/api/videos/v1/calibration", headers=headers, json={"frame_ts": 1.0, "points": consistent})
    assert len(calibration["overlay"]) == 10
    assert (tmp_path / "videos" / "v1" / "calibration.json").exists()
    assert client.get("/api/videos/v1/calibration", headers=headers).json()["calibration"]["frame_ts"] == pytest.approx(1.0)

    movement = client.get("/api/jobs/j1/movement", headers=headers)
    assert movement.status_code == 200
    report = movement.json()["movement"]
    assert report["players"][0]["player_id"] == 1
    assert report["players"][0]["total"]["distance_m"] == pytest.approx(0.9, abs=0.1)
    assert report["players"][0]["rallies"][0]["rally_id"] == "r1"

    replaced = client.put("/api/videos/v1/calibration", headers=headers, json={"frame_ts": 2.0, "points": [
        {"ref": "back_left_a", "x": 0.1, "y": 0.9}, {"ref": "back_right_a", "x": 0.9, "y": 0.9},
        {"ref": "back_left_b", "x": 0.3, "y": 0.2}, {"ref": "back_right_b", "x": 0.7, "y": 0.2}]})
    assert replaced.status_code == 200 and replaced.json()["calibration"]["point_count"] == 4
    assert client.delete("/api/videos/v1/calibration", headers=headers).status_code == 200
    assert client.get("/api/videos/v1/calibration", headers=headers).json()["calibration"] is None
    assert not (tmp_path / "videos" / "v1" / "calibration.json").exists()
    assert client.get("/api/jobs/j1/movement", headers=headers).status_code == 409
