# ShuttleStance

Local-first badminton video ingestion, player tracking, timestamped 2D pose estimation, rally-boundary review and rally clip export. The hosted frontend is optional; footage, models and detailed analysis run and remain on the user's computer.

## Quick start

Prerequisites: Python 3.11+, Node.js 20+, and FFmpeg/FFprobe on `PATH`.

```bash
npm install
python3 -m venv .venv
source .venv/bin/activate

# CPU PyTorch. For CUDA, install a compatible PyTorch CUDA build instead.
pip install 'torch>=2.2,<2.10' 'torchvision>=0.17,<0.25' --index-url https://download.pytorch.org/whl/cpu
pip install -r engine/requirements.txt
```

Open two terminals. In the first:

```bash
source .venv/bin/activate
npm run engine
```

The engine prints a browser pairing code and listens only on `127.0.0.1:8765`. In the second:

```bash
npm run dev
```

Open `http://localhost:3000`, choose an MP4 or MOV file, review its metadata, and select **Start processing**. The local development proxy authenticates browser requests to the engine.

Default storage is `~/.shuttlestance`. Existing `~/.rallyscope` installations are read without moving or deleting analysis. Override storage with `SHUTTLESTANCE_DATA_DIR`. The first run downloads YOLO weights; subsequent runs can work offline.

## Netlify + GitHub deployment

The repository includes `netlify.toml`, with `VITE_ENGINE_URL=http://127.0.0.1:8765` for the hosted frontend.

1. Create a Netlify site from the GitHub repository and accept the detected `npm run build` / `dist` settings.
2. The hosted frontend is https://shuttlestance.netlify.app. Allow that exact origin on the local engine. For example, on macOS/Linux:

   ```bash
   export SHUTTLESTANCE_ALLOWED_ORIGINS="https://shuttlestance.netlify.app,http://localhost:3000"
   npm run engine
   ```

   On PowerShell:

   ```powershell
   $env:SHUTTLESTANCE_ALLOWED_ORIGINS="https://shuttlestance.netlify.app,http://localhost:3000"
   npm run engine
   ```

3. Open https://shuttlestance.netlify.app and enter the pairing code printed by the engine. The browser exchanges it for an engine token and uses short-lived tickets for video playback and export downloads.

Only the static frontend is public. Do not expose the engine port publicly. Each user processes on their own computer; the developer's machine does not need to remain online.

## Implemented functionality

- **Ingestion:** MP4/MOV, FFprobe metadata, SHA-256 content identity, persistent video/job/rally IDs, preserved originals and original presentation timestamps.
- **Player tracking:** YOLOv8n person detection with ByteTrack over the full video. A separate trajectory/size consistency layer stabilises singles player slots. Raw detections, including courtside people, remain available.
- **2D pose:** YOLOv8n-pose in buffered candidate intervals; 17 COCO joints, normalised coordinates, detection/joint confidence, missing values, bounded interpolation and temporal median filtering. Raw and display values are separate.
- **Rally review:** motion/activity candidates with configurable buffers. Users can confirm or correct boundaries. Corrections preserve original detector values and invalidate only the affected pose checkpoint.
- **Playback:** play/pause, seek/scrub, approximate frame stepping, player boxes, skeleton overlays, player visibility and joint inspection.
- **Court calibration:** mark line intersections on any frame (the four back-line corners are the minimum; service-line intersections improve the fit and show how well it matches). The engine fits an image→court homography, reports the fit error per point and as an RMS value, draws the projected court lines over the video, and stores the calibration with the video. Nothing about the court needs to be known in advance.
- **Movement statistics:** for a completed job with a calibration, each player's tracked ground point is mapped to court metres and summarised for the whole tracked span or one rally: distance, mean and peak speed, time in the front/mid/rear court areas, mean distance from the base position and a top-down path map. It uses the existing tracking; no re-processing is needed.
- **Shuttle flights and shot candidates:** a full-frame-rate pass inside each rally interval finds the white, fast-moving shuttle outside the player boxes and links it into flights (start, end, apex, duration, frame coverage, path shape). Contact moments are inferred from the gap between consecutive flights near the same player — attributed "near the player" or, failing that, "by alternation" in singles — and listed with click-to-seek. The motion detector misses many frames (motion-blurred shots, or a shuttle close to a player), so untracked spans are common and are reported as such rather than filled in; a frame-by-frame diagnostic against a learned detector is in `download/shuttle-and-3d-pose-diagnostic.md`. The pass is resumable per rally, can be run or re-run on a completed analysis without redoing pose, and can be switched off in the run settings.
- **Optional learned shuttle detector (TrackNetV3):** the shuttle panel and the run settings offer `TrackNetV3` as an alternative to the motion detector. It is the authors' published network and checkpoint (MIT licence, [qaz812345/TrackNetV3](https://github.com/qaz812345/TrackNetV3)), re-implemented in `engine/tracknet.py` so the checkpoint loads unchanged. The weights (136 MB) are downloaded from the authors' Google Drive link on first use and checked against the published SHA-256, or can be placed manually at `~/.shuttlestance/models/TrackNet_best.pt`; without them the pass fails with instructions and nothing else changes. It reads eight frames at a time plus a median background image, so it assumes a fixed camera, needs no player boxes and still finds a motion-blurred fast shuttle. On the 14 s test clip it found the shuttle in 91% of the interval's frames (motion detector: about a third) at 0.13 s per frame on two CPU cores; a sliding-window ensemble option is about eight times slower and changed positions by a median of under 1 px. Positions are split into flights at sudden changes of direction, and gaps of up to three frames are straight-line interpolations marked as estimated. Contacts are attributed to the nearest player for the first contact of a rally and then alternate between the two players (singles only); a mistaken racket or a missed contact therefore swaps the players for the rest of that chain, which is why contacts are listed as candidates to review.
- **Rally export:** include or exclude reviewed rallies, then export one merged MP4 or one file per rally in a ZIP with a provenance manifest. **Accurate** quality re-encodes (libx264 CRF 18 / AAC) and cuts on the exact requested presentation timestamps. **Fast** quality stream-copies: each clip starts at the preceding keyframe and may include extra footage, which the application reports. Exports record progress, can be cancelled, retried and deleted, are flagged when rally boundaries change afterwards, and never modify the original.
- **Reliability:** progress, cancellation, resume, per-rally checkpoints, pose-only reprocessing, CPU fallback, automatic CUDA selection when supported, and model/pipeline hashes.

Rally candidates are not serve, contact or fault detections. Confidence describes activity separation, not correctness. Movement statistics inherit the accuracy of the tracking boxes, the court calibration and the assumption that the camera does not move during the clip; they are distances travelled by the tracked ground point, not footwork. Shuttle contacts are inferred between tracked flights, not detected at the racket; with the learned detector a racket can be followed for a few frames or a contact can be missed, which adds or removes a candidate and swaps the players attributed afterwards. Flight shapes describe the tracked path, not stroke names; a fixed camera is assumed. No shot classification, tactical analysis, professional comparison, 3D reconstruction, AI coaching or cloud synchronisation is claimed.

## Storage and data schemas

- `~/.shuttlestance/shuttlestance.sqlite3` (or the legacy `rallyscope.sqlite3`): videos, jobs, configurations, rally metadata (including the export include/exclude choice) and export records.
- `videos/<persistent-id>/original.*`: untouched source footage.
- `videos/<id>/frame_timestamps.npy`: FFprobe presentation timestamps.
- `videos/<id>/calibration.json`: the court calibration (frame timestamp, clicked points, homography and fit error) in normalised image coordinates, so it stays valid at any display size.
- `jobs/<job-id>/lightweight.npz`: compressed raw tracks, stabilised player boxes, motion and speed samples.
- `jobs/<job-id>/shuttle_<rally-id>.json`: flights, candidate contacts, the detector used and, for TrackNetV3, the per-frame positions with their confidence.
- `jobs/<job-id>/tracknet_background.npy`: the median frame TrackNetV3 uses as its background (created only when that detector runs).
- `models/`: YOLO weights and, when the learned detector has been used, `TrackNet_best.pt`.
- `jobs/<job-id>/pose_<rally-id>.npz`: compressed pose sequences with `timestamps`, `player_ids`, `detection_conf`, `boxes`, `raw_keypoints`, `keypoints`, `states` and `keypoint_names`.
- `exports/<export-id>/`: cut segments, the output file (`output.mp4` or `output.zip`) and `manifest.json` with the job, video hash, requested and measured intervals, review status, pipeline version and output SHA-256.

Pose arrays are `(player-sample, 17, 3)` with normalised x/y and confidence. Missing display coordinates are NaN (JSON `null`). States are `0` measured, `1` interpolated, `2` temporally filtered and `255` missing. Raw values are never overwritten.

Paths are relative to the local data root and are not portable cloud URLs. Use the application's deletion workflow to remove footage and associated metadata together.

## Validation

```bash
pip install -r engine/requirements-dev.txt
npm test
npm run build
```

The real-footage test used the 14.2-second, 1280×720 H.264 `demo.mp4` from [`yo-WASSUP/Good-Badminton`](https://github.com/yo-WASSUP/Good-Badminton/tree/main/videos), an Apache-2.0 repository. Footage is not bundled. Repository licensing does not necessarily grant rights to the underlying broadcast; it is used only for local validation.

See `download/validation-report.md` for measured results and limitations.

## Dependencies and licences

Ultralytics YOLOv8 / YOLOv8n-Pose 8.3.239 and ByteTrack are distributed under AGPL-3.0; review obligations at https://github.com/ultralytics/ultralytics/blob/main/LICENSE before distribution or network deployment. PyTorch, OpenCV, NumPy, SciPy, FastAPI, Uvicorn, React, TypeScript and Vite retain their respective licences.
