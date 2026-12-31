# Milestone validation report

Date: 2026-12-31 (milestone 1 results from 2026-12-29; rally export, court calibration and movement statistics added 2026-12-31)

## Result

The local end-to-end workflow is functional: MP4 import, FFprobe metadata, full-video player tracking, candidate active-play detection, buffered 2D pose estimation, persistent storage, synchronised skeleton playback, court calibration, per-player movement statistics and rally clip export.

The application was checked in a live browser, including import through the file picker, seeking to 12.5 seconds, playback, per-player visibility, joint inspection, reopening after engine/browser restarts, marking court intersections by clicking on the video, rally include/exclude, rally preview and export with download.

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

- `npm test`: **23 passed**. Tests cover conservative rally fallback, candidate generation, interpolation and missing joints, timestamp injection, identity-switch stabilisation, SQLite persistence/recovery, API authentication/origin pairing, manual rally correction, export cut accuracy, keyframe alignment, stream-copy A/V sync, export cancellation/failure recording, export API behaviour (selection, tickets, staleness, deletion), homography recovery on a synthetic oblique camera, rejection of invalid calibration input, movement distance/speed/zone statistics on a synthetic path and the calibration API lifecycle (save, read, delete, movement refusal before calibration), and a CORS preflight check for every HTTP method the frontend uses (GET, POST, PATCH, PUT, DELETE). Shuttle tests cover a synthetic flight on a parabola, rejection of motion that stays next to a player, contact inference by position and by alternation, and the shuttle API (checkpoints, queueing).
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

## Court calibration and movement test

Geometry: a doubles court 13.40 × 6.10 m, short service lines 1.98 m from the net, doubles long service lines 0.76 m from the back boundary lines, with 16 clickable line intersections. Coordinates are metres, with the origin at one back-line corner.

Real clip (same footage, frame at 3.00 s):

- The painted lines were first located from the pixels (`scripts/measure_court_lines.py`), and their 16 intersections were saved as the calibration. The projected court lines drawn over the video coincide with the painted lines on both halves, and the dashed net line passes through the net-post bases.
- **16-point fit: 1.6 cm RMS, 3.3 cm largest single-point error.** The application labels a fit below 3 cm "Good fit", 3–10 cm "Check the overlay" and above 10 cm "Poor fit — re-mark the points".
- Lines not used in the fit land where the rules put them: the singles sidelines project to 0.47 m and 5.63 m (regulation 0.46 m and 5.64 m) and the base of the net to 6.66 m (net line at 6.70 m).
- A fit using only the four back-line corners, the minimum input, predicts all twelve service-line intersections to within 4 cm.
- An earlier attempt that used the wall/floor edge as the far back line gave a 99.7 cm fit, which the "Poor fit" label flagged. A corner click aimed 4 pixels away from the measured intersection produced a 5 cm error on that point, shown in the per-point list.
- A scripted cross-origin preflight from the hosted frontend's origin for the calibration `PUT` was at first rejected with 400: the engine's CORS method list did not include `PUT`, which the same-origin development proxy cannot reveal. The method list now includes `PUT`, the preflight returns 200 with `Access-Control-Allow-Methods: GET, POST, PUT, PATCH, DELETE`, and a unit test fails if any method the frontend uses is dropped.
- Clicking on the video in the browser registered a corner within 1 display pixel of its measured position. "Fit court", "Adjust points" and "Remove" worked; after removal the movement panel shows a placeholder explaining that calibration is needed.

Movement from the existing 6 fps tracking (86 and 84 samples, 0.00–14.17 s), with no re-processing:

| Span | Player 1 | Player 2 |
| --- | --- | --- |
| Whole tracked span: distance | 21.5 m | 23.7 m |
| mean / peak speed | 1.52 / 4.07 m/s | 1.76 / 3.84 m/s |
| time by area | mid 84%, rear 13%, off court 4% | mid 94%, front 6% |
| unobserved (tracking gaps) | 0.0 s | 0.7 s |
| Rally 1 (2.50–14.00 s): distance | 19.2 m | 21.0 m |

- An independent recomputation from the raw tracking boxes without smoothing gives 26.7 m and 27.4 m; the 3-sample smoothing removes 14–19% of jitter path, so the reported distances are the lower, conservative figures. Smoothed positions differ from raw positions by a median of 8–10 cm (at most 46 cm at direction changes).
- Both players' paths lie inside their own halves, mostly in mid-court, which matches the footage.
- These figures describe this clip only and were not compared against manual measurement.

## Shuttle tracking test

Method: in every frame at the full frame rate, pixels that changed since the previous frame and are bright and unsaturated form a motion mask; every detected person box (all raw detections, 14 px margin) is removed; small compact blobs are linked into flights with a constant-velocity predictor. A flight needs at least 6 detections and must at some point move clear of the players, which discards racket and limb motion. No model is trained or downloaded for this stage.

Synthetic check: a white 6 px blob moving on a parabola over a static green court is tracked as one flight of 40 of 41 frames (the first frame has no previous frame to compare with), with the apex located within 2 px and a smoothness residual under 2 px; the same blob moving only just outside a player box is discarded.

Real clip (rally interval 1.50–14.20 s, 426 frames at 30 fps, 1280×720, fixed broadcast camera):

- The pass took about 5 seconds on CPU. It produced 486 candidate blobs, kept **8 flights** and discarded 135 tracks shorter than 6 frames and 6 that never left a player's body.
- The two clearest flights are high arcs: **5.97–7.17 s** (31 frames, 84% of frames, apex at the top of the frame) and **7.37–8.27 s** (23 frames). A 26-frame descending flight runs from 12.77 to 13.83 s; five shorter flights of 0.2–0.8 s complete the list.
- **4 contact moments** were inferred: 5.83 s (player 2, near the player), 7.27 s (player 1, by alternation), 8.37 s (player 2, by alternation) and 12.67 s (player 2, near the player; the gap before it is longer than the 0.7 s contact window, so a new chain starts). The 7.27 s contact was checked against the frames: the near player's racket reaches the top of its swing at 7.20 s and follows through at 7.27 s.
- Drawn over the video, the tracked arc passes through the visible shuttle at its apex.
- Flights cover 5.2 s of the 12.7 s interval (**41%**). A later frame-by-frame check against a learned reference trajectory (see `download/shuttle-and-3d-pose-diagnostic.md`) showed that the untracked spans are mostly not fast shots. Between 8.9 and 12.3 s the clip contains net shots and a high lift, and the shuttle is visible and moving slowly in most frames. It is lost because motion blur and low contrast defeat the brightness thresholds in about a quarter of these frames, because a player box removes it in about another fifth, and because the remaining detections break into fragments shorter than the six frames the stage requires.

Limits: the stage assumes a fixed camera and a white shuttle. At 30 fps a fast drive or smash is smeared into a faint streak 20–40 px long whose colour mixes with the background, so the brightness thresholds miss many such frames. This clip contains no smash, so smash behaviour has not been measured on it. Contacts are inferred between flights, not seen at the racket; the "by alternation" rule is only valid for singles. Flight shapes (high arc, descending, flat and fast) describe the tracked path, not stroke names. White racket or clothing motion close to a player can still produce short spurious flights.

### Optional learned detector (TrackNetV3)

Method: the published TrackNetV3 network and checkpoint (11,341,000 parameters) are re-implemented in `engine/tracknet.py`; the checkpoint loads strictly (state-dict keys and parameter count are checked by a unit test). Eight consecutive frames, resized to 512×288, plus a median background image form the input; the output is one heat map per frame and the shuttle position is the centre of the region above 0.5. The detector is streamed eight frames at a time so memory does not grow with rally length, and it is selected per run (`shuttle_detector: "tracknetv3"` in the run settings or the shuttle panel). It is not the default: the motion detector remains the default and the existing results are unchanged.

Equivalence with the official implementation: on the test clip the non-overlapping mode finds the shuttle in 389 of 426 frames, with positions within a median of 0.7 px (maximum 4.3 px) of the official `predict.py` runner's output. The sliding-window ensemble agrees with the official runner's stride-1 output within a median of 0.5 px on 96 common frames of a 100-frame section; the four remaining frames had a peak above 0.5 in some window but a blended heat map below 0.5, so they are reported as not visible.

Real clip (same interval, 2 CPU cores, no GPU):

| | Motion detector | TrackNetV3 |
|---|---|---|
| Run time | about 5 s | 65 s (0.13 s per frame); ensemble 1.05 s per frame |
| Flights | 8 | 16 (2 tracks shorter than 3 frames discarded) |
| Candidate contacts | 4 | 15 |
| Interval covered by flights | 5.2 s of 14.0 s (37%) | 12.3 s of 14.0 s (88%) |
| Frames with a detection | not recorded | 383 of 420 (91%) |

Checks against the frames: the detector's position lies on the visible shuttle in spot checks at 4.2, 4.9, 5.7 and 7.2 s, including two moments where the motion detector reports nothing. Contacts at 4.22 s (far player, net shot), 4.88 s (near player lifting at the net while the far player stands directly behind), 5.68 s (far player at the back) and 7.18 s (near player) agree with the frames.

Contact attribution changed for both detectors as a result: the body boxes could not separate the two players at the net (the racket is outside the box and one player overlapped the other, so "nearest box" picked the far player at 4.88 s and 7.18 s). The first contact of a chain is still attributed to the nearest box; every later contact is attributed to the other player, as singles require, and each contact records which rule was used.

Limits: between 9.1 and 9.6 s the detector follows a faint object along the net tape at 0.6–0.88 confidence that ends at the far player's racket head; whether this is the shuttle or the racket could not be settled from the frames. If it is the racket, the contact at 9.52 s is spurious and the players attributed after it are swapped. The test clip has no smash, so smash behaviour is still unmeasured. A moving camera invalidates the median background image. These figures describe one clip and were not compared against a manually labelled trajectory.

## Hosted frontend

`https://shuttlestance.netlify.app` serves the production build with the engine URL baked in and security headers present. The engine answers the browser's private-network preflight for allowed origins (`Access-Control-Allow-Private-Network: true`) and still returns 403 for disallowed origins. Preflight requests succeed for every method the frontend uses (GET, POST, PATCH, PUT and DELETE). **The path from a public HTTPS page to the loopback engine has only been verified with scripted requests, not from a real browser session on the user's machine**; browser policies for local-network access differ by vendor and version.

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
10. **Movement statistics are approximations.** The player position is the bottom-centre of the tracking box, not the feet, so lunges, leans and jumps displace it by tens of centimetres. Speeds are polyline averages over 6 fps samples and underestimate brief bursts. The calibration assumes a fixed camera for the whole clip; a pan, tilt or zoom invalidates it. Steps, landings, footwork type and court coverage are not measured.
11. **Scope.** Shuttle flights are tracked only where the shuttle leaves a visible streak (see the shuttle section); there is no racket tracking, stroke classification from pose, tactical analysis, professional comparison, 3D reconstruction, AI coaching or cloud synchronisation in this milestone.
