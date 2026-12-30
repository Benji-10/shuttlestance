# Milestone validation report

Date: 2026-12-31 (milestone 1 results from 2026-12-29; rally export added 2026-12-31)

## Result

The local end-to-end workflow is functional: MP4 import, FFprobe metadata, full-video player tracking, candidate active-play detection, buffered 2D pose estimation, persistent storage, synchronised skeleton playback and rally clip export.

The application was checked in a live browser, including import through the file picker, seeking to 12.5 seconds, playback, per-player visibility, joint inspection, reopening after engine/browser restarts, rally include/exclude, rally preview and export with download.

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

- `npm test`: **15 passed**. Tests cover conservative rally fallback, candidate generation, interpolation and missing joints, timestamp injection, identity-switch stabilisation, SQLite persistence/recovery, API authentication/origin pairing, manual rally correction, export cut accuracy, keyframe alignment, stream-copy A/V sync, export cancellation/failure recording and export API behaviour (selection, tickets, staleness, deletion).
- `npm run build`: TypeScript and production Vite build passed.
- Preview check: port 3000 returned HTTP 200 and `status: ready`.
- At pose timestamp 3.166667 seconds, both skeletons aligned with the original frame at presentation timestamp 3.166667 seconds.
- At the previously problematic 12.500-second frame, both players had aligned skeletons after identity stabilisation.
- Engine restart preserved the completed job, rally metadata, checkpoints and model hashes.
- Pose-only reprocessing applied new buffers and completed without changing the tracking checkpoint's SHA-256.
- Cancellation stopped an active worker with status `cancelled`; resume subsequently completed successfully.
- Browser import, seek, play/pause, player toggles and joint confidence inspection were exercised.
- Manual rally correction changed the real clip's interval to 2.00–14.00 seconds, retained original boundaries and completed an affected-interval pose refresh.

## Rally export test

Runtime: FFmpeg 7.1.6 with libx264 and AAC. All cuts are made from the preserved original with FFmpeg argument lists (no shell).

Synthetic clip (6 s, 160×120, 30 fps, keyframe every 1 s, tone bursts every 0.5 s):

- **Accurate, merged, rallies 1.2–2.4 s and 3.5–5.0 s:** the output contains exactly **81 video frames** (36 + 45) and lasts 2.7 s (±0.05 s). Output size, SHA-256 and manifest entries match the stored export record.
- **Fast (stream copy), individual:** each clip starts on the keyframe at or before the requested start (1.0 s and 3.0 s) and ends at or after the requested end. Because stream copy applies the cut duration to decode timestamps, clips overshoot the requested end by up to the encoder's B-frame reorder depth (5 frames in this test); the recorded `exported_end_ts` is measured from the real last video frame.
- **A/V sync:** a tone burst coinciding with the cut keyframe stays aligned with the first exported frame to within 0.3 ms. This is a regression test, so a future change to the stream-copy timestamp handling cannot silently break sync.
- **Cancellation and failure:** a cancelled export is recorded as `cancelled` with no output; a missing source file is recorded as `failed` with a readable error. Both can be retried and deleted.

Real clip (same 14.2 s, 1280×720, 30 fps footage as above, rally corrected to 2.00–14.00 s):

- **Accurate, merged:** 12.000 s, **360 frames**, 1.87 MB. The first exported frame matches source frame 60 (presentation timestamp 2.000 s) more closely than any neighbouring frame (mean absolute pixel difference 0.73 against ≥1.0 for frames 56–59 and 61–64; the non-zero value is re-encoding at CRF 18).
- **Fast, individual:** the exported interval is **0.00–14.13 s**, not 2.00–14.00 s. This clip contains a single keyframe (at 0 s), so a stream copy cannot start later than the beginning of the file. The application reports the measured interval and shows "includes 2.1 s outside the rally boundaries". Fast export is only useful when the source has frequent keyframes, as most phone and camera recordings do.
- Cancel-before-start, retry, delete, ticket download (correct `Content-Disposition` attachment filename, 2,499,005 bytes), refusal to export while the job is re-processing (409) and "stale" marking after a later boundary change were all exercised through the API and the browser.
- Interrupting the engine during a pose refresh and restarting it recovered the job (attempt 3) and completed it.

## Hosted frontend

`https://shuttlestance.netlify.app` serves the production build with the engine URL baked in and security headers present. The engine answers the browser's private-network preflight for allowed origins (`Access-Control-Allow-Private-Network: true`) and still returns 403 for disallowed origins. **The path from a public HTTPS page to the loopback engine has only been verified with scripted requests, not from a real browser session on the user's machine**; browser policies for local-network access differ by vendor and version.

## Known limitations

1. **Accuracy is not benchmarked.** Only one real clip and one camera angle were tested. There are no manually labelled PCK/OKS, detection precision/recall, identity-switch accuracy or court-position metrics. The application must not present its outputs as validated coaching measurements.
2. **Player selection is heuristic.** Dominant track selection and trajectory/size matching worked for this fixed broadcast view, but courtside people, unusual camera angles, zoom changes, occlusion and player crossings can still cause missing or switched identities. Camera cuts are not solved. Raw detections remain available for future correction and validation.
3. **Rally boundaries are candidates only.** The final detector produced one broad interval, 1.166667–14.166667 seconds, to avoid aggressively discarding play. It does not detect serves, contacts, faults or shuttle visibility and may include non-rally activity. Confidence is activity-separation confidence, not rally correctness.
4. **Sampling is not native-frame processing.** Full-video tracking defaults to 6 fps and pose to 12 fps. Rapid motion between samples is not measured. Playback selects the nearest stored pose within a tolerance; it does not create new model measurements for every video frame.
5. **Interpolation is limited.** Only short gaps for the same stabilised player are interpolated. Leading/trailing and long-gap joints remain missing. A three-frame median reduces jitter but can still affect very fast movements; raw model values are stored separately.
6. **Variable frame rate and rotation are not fully validated.** The implementation reads and preserves FFprobe presentation timestamps and a unit test injects non-uniform timestamps, but no real VFR or rotated match clip was tested. Browser playback of MOV also depends on the browser/codec; no proxy transcoder is included yet.
7. **GPU execution was not tested.** CPU execution passed. CUDA selection/fallback exists but requires validation on a CUDA-enabled machine.
8. **Recovery granularity is limited.** Pose checkpoints are per rally; cancelling an in-progress rally can discard that rally's partial pose work while preserving earlier rallies. Interruption during initial full-video tracking restarts that tracking stage rather than resuming ByteTrack mid-stream. Exports reuse completed segments on retry but restart the in-progress segment.
9. **Export accuracy depends on the mode.** Accurate mode re-encodes, so the output is not bit-identical to the source and the first exported frame is the frame at or after the requested start. Fast mode depends on the source's keyframe layout and can include footage before or after the rally; its end is measured, not requested. Neither mode edits the original. Only H.264/AAC sources and MP4 output were tested; other codecs fall back to the same settings and were not validated.
10. **Scope.** No court calibration, shuttle/racket tracking, shot classification, tactical analysis, professional comparison, 3D reconstruction, AI coaching or cloud synchronisation is implemented in this milestone.
