# Milestone 1 validation report

Date: 2026-12-29

## Result

The local end-to-end workflow is functional: MP4 import, FFprobe metadata, full-video player tracking, candidate active-play detection, buffered 2D pose estimation, persistent storage, and synchronised skeleton playback.

The application was checked in a live browser, including import through the file picker, seeking to 12.5 seconds, playback, per-player visibility, joint inspection, and reopening after engine/browser restarts.

## Models and dependencies

- **Player detection:** YOLOv8n (`yolov8n.pt`), COCO person class.
- **Tracking:** ByteTrack, followed by a separate trajectory/size consistency layer for stable singles player slots. All raw detections are retained.
- **2D pose:** YOLOv8n-Pose (`yolov8n-pose.pt`), 17 COCO keypoints. This includes shoulders, elbows, wrists, hips, knees and ankles. Feet are represented approximately by ankles; there are no separate toe/foot landmarks.
- **Runtime tested:** Python 3.12.16, PyTorch 2.9.1+cpu, Torchvision 0.24.1+cpu, Ultralytics 8.3.239, OpenCV 5.1.0, FastAPI 0.128.0.
- **Pipeline:** version `1.0.0`. Both model SHA-256 hashes are stored with the job.

Nano pose was retained for CPU practicality. On two difficult frames, nano inference took approximately 0.071–0.109 seconds per frame; small pose took approximately 0.181–0.251 seconds. These are single-frame measurements in this sandbox, not throughput benchmarks.

## Real-footage test

- Source: `demo.mp4` from https://github.com/yo-WASSUP/Good-Badminton/tree/main/videos (repository licence: Apache-2.0; underlying broadcast footage is not redistributed with this project).
- Clip: 14.2 seconds, 1280×720, H.264, 30 fps, 426 frames.
- Ingested through the local API and browser file picker. The imported original's SHA-256 is `b60cc98c5c5066e31eed777c6cf92bc2d4899d210a5f7285d7358ee7c63d7b26`.
- Full-video sampling: 86 samples per selected player at 6 fps.
- Raw output: 596 person detections across all raw track IDs.
- Stabilised players: IDs 1 and 2. ID 1 had 86/86 samples; ID 2 had 84/86 samples.
- Final pose pass: 315 player samples at 12 fps, containing both player IDs.
- Joint coverage across stored player samples: 93.13% measured or temporally filtered, 1.64% interpolated, and 5.23% missing. These are **coverage/availability figures, not accuracy scores**.
- CPU timing: fresh full runs in the final tracking configuration took approximately 22–23 seconds for this 14.2-second clip, excluding initial weight download. The final pose-only pass covered 13.53 seconds of buffered footage and took 13.52 seconds. Longer matches and slower CPUs will scale differently.

## Checks passed

- `npm test`: **8 passed**. Tests cover conservative rally fallback, candidate generation, interpolation and missing joints, timestamp injection, identity-switch stabilisation, SQLite persistence/recovery, API authentication/origin pairing, and manual rally correction.
- `npm run build`: TypeScript and production Vite build passed.
- Preview check: port 3000 returned HTTP 200 and `status: ready`.
- At pose timestamp 3.166667 seconds, both skeletons aligned with the original frame at presentation timestamp 3.166667 seconds.
- At the previously problematic 12.500-second frame, both players had aligned skeletons after identity stabilisation.
- Engine restart preserved the completed job, rally metadata, checkpoints and model hashes.
- Pose-only reprocessing applied new buffers and completed without changing the tracking checkpoint's SHA-256.
- Cancellation stopped an active worker with status `cancelled`; resume subsequently completed successfully.
- Browser import, seek, play/pause, player toggles and joint confidence inspection were exercised.
- Manual rally correction changed the real clip's interval to 2.00–14.00 seconds, retained original boundaries and completed an affected-interval pose refresh.

## Known limitations

1. **Accuracy is not benchmarked.** Only one real clip and one camera angle were tested. There are no manually labelled PCK/OKS, detection precision/recall, identity-switch accuracy or court-position metrics. The application must not present its outputs as validated coaching measurements.
2. **Player selection is heuristic.** Dominant track selection and trajectory/size matching worked for this fixed broadcast view, but courtside people, unusual camera angles, zoom changes, occlusion and player crossings can still cause missing or switched identities. Camera cuts are not solved. Raw detections remain available for future correction and validation.
3. **Rally boundaries are candidates only.** The final detector produced one broad interval, 1.166667–14.166667 seconds, to avoid aggressively discarding play. It does not detect serves, contacts, faults or shuttle visibility and may include non-rally activity. Confidence is activity-separation confidence, not rally correctness.
4. **Sampling is not native-frame processing.** Full-video tracking defaults to 6 fps and pose to 12 fps. Rapid motion between samples is not measured. Playback selects the nearest stored pose within a tolerance; it does not create new model measurements for every video frame.
5. **Interpolation is limited.** Only short gaps for the same stabilised player are interpolated. Leading/trailing and long-gap joints remain missing. A three-frame median reduces jitter but can still affect very fast movements; raw model values are stored separately.
6. **Variable frame rate and rotation are not fully validated.** The implementation reads and preserves FFprobe presentation timestamps and a unit test injects non-uniform timestamps, but no real VFR or rotated match clip was tested. Browser playback of MOV also depends on the browser/codec; no proxy transcoder is included yet.
7. **GPU execution was not tested.** CPU execution passed. CUDA selection/fallback exists but requires validation on a CUDA-enabled machine.
8. **Recovery granularity is limited.** Pose checkpoints are per rally; cancelling an in-progress rally can discard that rally's partial pose work while preserving earlier rallies. Interruption during initial full-video tracking restarts that tracking stage rather than resuming ByteTrack mid-stream.
9. **Scope.** No court calibration, shuttle/racket tracking, shot classification, tactical analysis, professional comparison, 3D reconstruction, AI coaching or cloud synchronisation is implemented in this milestone.
