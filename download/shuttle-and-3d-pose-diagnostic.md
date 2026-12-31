# Diagnostic: 3D pose estimation and fast shuttle tracking

Date: 2026-12-31. Scope: review of the current pose and shuttle-tracking implementation against the master specification, with measurements on real footage. The existing tracking implementation has not been replaced; the only code change is a crash fix described under "Defect found and fixed".

## Summary

1. **The "41 % tracked" result is not caused by fast shots vanishing between frames.** On the test clip the shuttle is visible and moving slowly in most of the span the tracker reports as empty (8.9–12.3 s contains net shots and a high lift). A learned detector, TrackNetV3, finds the shuttle in 95 % of the clip's frames. The current tracker reports a position in 35 % of those frames.
2. **The shuttle is lost at three stages, in roughly equal measure.** In the frames where TrackNetV3 is confident: the brightness/change thresholds find no usable blob in 24 %; a player box removes the blob in 22 %; and of the 54 % that are detected, a further 19 % are dropped by the linking rules (at least six consecutive detections, at most two missed frames, clearance from players).
3. **Fast shots fail for a different reason: motion blur.** At 85–105 px per frame (measured on a second clip) the shuttle is a faint streak 20–40 px long whose colour mixes with the background. A "bright and unsaturated" threshold cannot find it; TrackNetV3 still located those frames.
4. **The test clip contains no smash.** Its fastest movements are about 80 px per frame, immediately after a serve and a drive. Statements about smashes in the earlier validation notes were not measured and have been corrected.
5. **TrackNetV3 is accurate on this footage and cheap enough to run on a CPU.** Where both trackers have a position they agree within about 1–5 px. On this 2-core CPU it ran at 0.14 s per frame with non-overlapping windows and 1.15 s per frame with the full sliding-window ensemble. Its licence (MIT) covers the weights.
6. **Off-the-shelf 3D pose models are not reliable on fast sport movements.** In a published sports benchmark, 3D lifting models trained on ordinary lab data had mean joint errors of 23–26 cm on athletic movements; training on sports data reduced this to about 10 cm, and velocity estimates stayed unreliable. A 3D stage is feasible but must be built as an estimate with stated uncertainty, not as a measurement.
7. **Defect found and fixed:** a first-time processing job crashed at the shuttle stage (`KeyError: 'shuttle_status'`). The fix is one line plus a guard, with a regression test; 24 tests pass.

## What was measured

| Item | Value |
| --- | --- |
| Test clip (`demo.mp4`) | 14.2 s, 1280×720, 30 fps, 426 frames, fixed elevated broadcast camera, real-time (no slow motion) |
| Second clip (`demo1.mp4`) | 34.6 s, 1039 frames, same camera set-up; a 5.8 s passage containing its fastest shots was cut out for frame-by-frame comparison |
| Machine | 2 CPU cores, 8 GB RAM, no GPU |
| Current pipeline | Re-run from scratch on the test clip through the local engine (person boxes, pose, shuttle pass) |
| Reference trajectory | Official TrackNetV3 checkpoint, run with the repository's own input pipeline; checked by eye on 17 frames |
| Diagnostic scripts | `scripts/diagnose_shuttle.py` (per-frame view of each detector stage), `scripts/diagnose_shuttle_tracks.py` (replays the tracker and keeps discarded tracks), `scripts/evaluate_shuttle_tracker.py` (scores against a reference), `scripts/run_tracknetv3.py` (runs TrackNetV3 and records confidence) |

## Part B. Why the current shuttle tracker misses the shuttle

### B1. The untracked span is not fast play

The earlier note said that between 8.9 and 12.3 s "no shuttle streak exists in any frame" because the players exchange fast flat shots. Frame-by-frame inspection shows otherwise:

| Time | What the frames show | Shuttle speed (px per frame, median / maximum) |
| --- | --- | --- |
| 9.1–10.3 s | A net shot by the far player crossing the net towards the near player, who meets it at about 10.35 s | 8.8 / 29.8 |
| 10.5–11.3 s | Further net play around the net tape | 9.6 / 29.5 |
| 11.4–12.7 s | A high lift to the far back-left corner, rising above the advertising boards and falling to the far player | 9.7 / 24.3 |

Across the whole clip the reference trajectory moves a median of 8 px per frame (90th percentile 22 px, 99th percentile 51 px). Its largest single steps (76–81 px) occur in the few frames immediately after the serve, a drive and a lift, that is, right after contacts. This is a rally of serves, clears, lifts, net shots and one drive; it has no smash.

![Both trajectories over the court](diagnostic-figures/shuttle-trajectories-demo.png)

*Line with dots: TrackNetV3 positions for the whole rally. Green rings: the points the current tracker reports. The rally's full path is visible to the learned detector; the current tracker keeps only parts of the arcs.*

### B2. Where in the pipeline the shuttle is lost

The table uses the 365 frames in the rally interval where TrackNetV3 is confident. "Candidate" means the current detector produced a blob within 12 px of the reference position after removing player boxes. "Masked" means a bright moving blob was there but a player box removed it.

| Stage | Frames | Share |
| --- | --- | --- |
| Reference frames (TrackNetV3 confident) | 365 | 100 % |
| Current detector has a candidate at the shuttle | 198 | 54 % |
| Blob present but removed by a player box | 80 | 22 % |
| No bright moving blob at the shuttle at all | 87 | 24 % |
| Current tracker reports a flight point | 128 | 35 % |

The three losses have distinct causes:

- **Detection thresholds (24 %).** The detector requires pixels that changed by more than 40 grey levels since the previous frame, are bright (value above 150) and unsaturated (saturation below 90). A moving shuttle is motion-blurred; its pixels mix with the background, so they become dimmer and more coloured. It also disappears against white lines and white clothing, and is very small (4–20 px) at the far end of the court.
- **Player-box masking (22 %).** Every detected person box is enlarged by 14 px and removed from the motion mask. The boxes come from samples taken six times per second, so they can be up to three frames stale while a player lunges. Net shots, lifts and any shot close to a player are removed along with the player.
- **Linking and acceptance rules (19 %).** A flight needs at least six detections and may miss at most two frames. With detections missing in nearly half the frames, real flights break into short fragments: the run discarded 157 fragments shorter than six frames and kept 8 flights. A further rule rejects any track that never moves 6 % of the frame width away from every person box; this removes genuine net play.

### B3. Relaxing the rules does not rescue the motion detector

Each row re-runs the unchanged tracker with the listed constants changed and scores it against the reference (388 confident frames).

| Variant | Flights kept | Reference frames covered | Points away from the reference |
| --- | --- | --- | --- |
| Current settings | 8 | 33 % | 9 |
| No player-box masking | 577 | 69 % | 8,516 |
| Allow six missed frames | 8 | 36 % | 19 |
| Minimum three detections | 27 | 34 % | 75 |
| Clearance threshold 2 % instead of 6 % | 13 | 41 % | 29 |
| Lower brightness and change thresholds | 16 | 37 % | 67 |
| All of the above together | 167 | 55 % | 683 |
| All of the above, no masking | 891 | 75 % | 10,814 |

No single rule is the bottleneck. High coverage is only reached by removing the player mask and loosening every threshold, which produces a thousand times more false points. The motion detector cannot separate the shuttle from white shirts, socks and rackets without the mask, and cannot see the shuttle near players with it.

### B4. What happens on fast shots

The second clip contains shots moving up to 105 px per frame (roughly a metre per frame, about 30 m/s at this camera scale). The crops below are centred on TrackNetV3's positions for its fastest frames.

![Fast shots in the second clip](diagnostic-figures/fast-shots-demo1.png)

*At 90–105 px per frame the shuttle is a faint elongated streak, not a white dot. Against the blue and red advertising boards its contrast is low. TrackNetV3's confidence on these frames was 0.58–0.79.*

On the 5.8 s cut of this passage, TrackNetV3 was confident in all 174 frames; the current tracker kept 6 flights covering 47 % of the frames. Of the five frames in which the shuttle moved at least 60 px, the current detector produced a candidate in two.

So for genuinely fast shots the first failure is detection under motion blur. Two further points follow from the frame rate:

- **The footage is 30 frames per second of real time.** A shuttle that moves a metre per frame is measured at one-metre intervals; no processing can recover what happened between frames. Slow-motion replays in a broadcast only exist where the broadcaster used a high-speed camera, and then they are different, denser footage. Interpolating video frames adds no measurements.
- **Fast flights are short.** At 100 px per frame the shuttle crosses the court in a handful of frames, so rules that require six consecutive detections will reject even a perfectly detected smash.

### B5. TrackNetV3 on this footage

| Property | Result |
| --- | --- |
| Confident position (heatmap peak above 0.5) | 406 of 426 frames (95 %) on the test clip; 961 of 1,039 (93 %) on the second clip with coarse windows |
| Frames where it is unsure | 2.07–2.60 s and 12.63–12.70 s, both at player contacts, plus one frame at 1.6 s |
| Agreement with the current tracker where both have a point | within about 1–5 px (one outlier at 26 px) |
| Check by eye | 17 frames viewed: 14 show the shuttle at the predicted position (some only as a faint streak), 2 are ambiguous next to a racket, 1 is unclear |
| Model | 11.3 million parameters; input: 8 frames at 512×288 plus a median background image; output: one heatmap per frame |
| Gap filling | A separate small network (InpaintNet, 0.5 million parameters) fills missing positions along a 16-frame window |
| Speed on this CPU (2 cores) | 0.14 s per frame with non-overlapping windows; 1.15 s per frame with the sliding-window ensemble |
| Speed reported by the authors | 25.1 frames per second (hardware not stated); the repository supports CUDA, Apple Silicon and CPU |
| Accuracy reported by the authors (their own test split) | 97.5 % accuracy, 97.8 % precision, 99.3 % recall, against 95.0 % accuracy for TrackNetV2 and 57.8 % for YOLOv7 |
| Licence | MIT, explicitly covering the pretrained weights |

![Spot check of TrackNetV3](diagnostic-figures/tracknet-spot-check.png)

*Crops centred on TrackNetV3's positions in twelve frames the current tracker misses. The shuttle is visible at the centre in most of them, including heavily blurred shots against the red background.*

Caveats: TrackNetV3 was used as a reference, not as manual ground truth. The diagnostic runner averages peak positions of overlapping windows rather than averaging heatmaps as the official script does, so positions may differ by a pixel or two. TrackNetV3 has no notion of physics and can be wrong near players; its unsure frames are exactly at contacts, where a trajectory model is needed.

### B6. Answer to the question "what is the main issue?"

In order of importance on this footage:

1. **Detection failure** caused by motion blur, low contrast and small size (and, on fast shots, the dominant cause).
2. **Removal by player boxes**, which deletes net play and shots near players.
3. **Temporal tracking rules** that cannot bridge missing detections and reject short flights.
4. **Frame sampling** (30 fps) is a hard limit only for the fastest shots and cannot be changed by software.
5. **Resolution** (720p) contributes: the shuttle is 4–20 px long. It is not the main issue.
6. **Training data mismatch** does not apply to the current detector, which is hand-written. For learned models it matters, which is why validation must include footage outside their training set.

## Part A. 3D pose estimation

### A1. What exists now

The pipeline detects 17 COCO joints per player with YOLOv8n-pose at 12 frames per second, in normalised image coordinates, with a confidence and a state per joint. On the test clip (327 player samples): wrists are never marked missing but have the lowest confidence of the limb joints (0.83–0.84, against 0.98 for shoulders), and head joints are often missing (nose 17 %, eyes 25–37 %) because the far player is small and looks away. These are coverage figures; no position has been checked against ground truth.

### A2. What the evidence says about single-camera 3D pose in sport

The most relevant public evidence found is AthletePose3D (CVPR workshop 2025), a benchmark of high-speed athletic movements with marker-free ground truth from up to 12 synchronised cameras at 60–120 fps. It covers running, track and field and figure skating, not badminton. Its results:

| Model and training data | Mean joint error (MPJPE) | After Procrustes alignment |
| --- | --- | --- |
| MotionAGFormer trained on Human3.6M only | 257 mm | 96 mm |
| TCPFormer trained on Human3.6M only | 234 mm | 102 mm |
| MotionAGFormer trained on AthletePose3D | 100 mm | 32 mm |
| TCPFormer trained on AthletePose3D | 99 mm | 31 mm |

Models trained on ordinary laboratory motion lose about 20–26 cm per joint on fast sport movements, with the largest errors at knees and ankles. Training on sport motion roughly halves the error but does not make the result precise. The same study found that joint angles correlated well with ground truth while joint velocities did not (3D lower-limb velocity correlation 0.11). The dataset is licensed for non-commercial research.

Two further sources are relevant. ProPose (AAAI 2025) is a lifting method that predicts a distribution over 3D poses rather than a single answer. RacketVision (2025) is a benchmark of broadcast table tennis, tennis and badminton with shuttle positions and racket poses annotated in 2D; its badminton part is the largest (461 clips, about 4,600 s). It has no 3D annotations.

Several items could not be verified in this session because the web look-up allowance ran out: the sports covered by SportsPose (a 3D sport-pose dataset with 176,000 poses from 24 subjects), TrackNetV6, LiteTrack, and whether any public 3D badminton pose dataset exists. They are listed as open items below.

### A3. Options compared

| Approach | Accuracy on sport motion | Temporal consistency | Occlusion handling | Hardware | Camera-angle suitability | Consistent skeleton across cameras |
| --- | --- | --- | --- | --- | --- | --- |
| Lifting 2D joints to 3D with a temporal model (MotionBERT, MixSTE, MotionAGFormer, TCPFormer class) | Poor without sport data (23–26 cm); about 10 cm after training on sport data | Good: the model sees a window of frames | Missing 2D joints must be interpolated first; depth of an occluded limb is a guess | Light: a few million parameters, runs on CPU | Works from any angle that the 2D detector handles; the model itself is view-agnostic | Yes, if all cameras use the same 2D joint set |
| Video mesh recovery (WHAM, GVHMR, HMR 2.0 class) | Not measured on badminton; built for everyday motion | Good | Body shape fills in occluded parts, which can hide errors | Moderate to heavy; GPU recommended | Sensitive to unusual poses and to subjects far from the camera | Yes, a body mesh gives a fixed skeleton |
| Court-constrained optimisation on top of lifted poses | Removes some errors (foot contact, bone lengths); cannot create missing depth | Good | Depends on the 2D input | Light | Requires the court calibration | Yes, court-aligned coordinates |
| Full 3D scene reconstruction (multiple cameras or depth) | Highest | Good | Good | Heavy; needs extra equipment | Requires a calibrated camera rig | Yes |

### A4. Recommended approach

Do not build full 3D scene reconstruction. Add a lifting stage that turns the existing 2D observations into an estimated 3D pose per player, keeps the 2D observations untouched as the record of what was seen, and reports how uncertain each 3D joint is.

1. **Keep the 2D observations as the source of truth.** The 3D result is stored separately, with a state per joint (measured, interpolated, estimated), in the same spirit as the current pose checkpoints.
2. **Lift with a temporal model run as an ensemble.** Use a published temporal lifting model, evaluated in several variants (several weight sets or input windows), and treat the spread between variants as the per-joint uncertainty. A probabilistic lifting model such as ProPose is an alternative that produces this spread directly.
3. **Impose what is physically known.** Each player's bone lengths must stay constant over time; a foot that is on the ground must lie on the court plane, using the existing court calibration; motion must be smooth without smoothing away fast swings. These constraints correct errors but must not move joints beyond their 2D uncertainty.
4. **Use one fixed skeleton definition** (the existing 17 joints in a fixed order) for every camera, in coordinates relative to the player's pelvis and, where a calibration exists, aligned to the court. This is what allows comparisons across cameras and against a professional library.
5. **Show uncertainty in the interface.** A 3D joint should be drawn with a width or transparency that reflects its uncertainty, and velocity-based figures should be labelled as unreliable until validated.
6. **Expect limited accuracy.** Until a badminton-specific validation exists, the 3D pose should be described as an estimate suitable for shot type and body orientation, not for biomechanical measurement.

## Hardware requirements

Measured on the 2-core, 8 GB, no-GPU machine used for this diagnostic:

| Component | Requirement |
| --- | --- | --- |
| Current pipeline (tracking, pose, motion-based shuttle) | Runs on CPU; a fresh job on the 14 s clip took 31 seconds on this machine |
| TrackNetV3, non-overlapping windows | 0.14 s per frame on 2 CPU cores (about 7 frames per second of footage) |
| TrackNetV3, full sliding-window ensemble | 1.15 s per frame on 2 CPU cores; the authors report 25 frames per second on an unstated GPU |
| Memory | The reference implementation holds every frame of a clip in memory (2.9 GB for 35 s of 720p); a production version should stream frames |
| 3D lifting (estimated, not measured) | Light: lifting models have a few million parameters and process joint coordinates only, so a CPU is sufficient; the 2D detector is the larger cost |
| Recommended for routine use | Any recent 4-core CPU with 8 GB RAM for TrackNetV3 with non-overlapping windows; an entry-level CUDA GPU (4 GB or more) or an Apple Silicon Mac if the sliding-window ensemble is wanted at or above real time |
| For better fast-shot measurements | Footage recorded at 120 or 240 frames per second (most phones offer this) gives the tracker more frames per shot; this is the only way to obtain information that 30 fps footage does not contain |

## Validation approach on real badminton footage

1. **Build a small manual benchmark.** From at least three videos, including the two clips here and broadcast footage that contains smashes, sample 300–500 frames across shuttle speeds, court positions and distances from players. Mark the shuttle position by hand using the zoomed contact-sheet tool (`scripts/diagnose_shuttle.py --sheets`), and have a second pass re-check one frame in ten.
2. **Report detection metrics by speed band.** The share of frames with a position within 5, 10 and 20 px of the manual position, for bands of 0–15, 15–40, 40–80 and above 80 px per frame; plus the share of in-flight frames covered, the number of fragments per flight and the error in contact time against manually marked contacts.
3. **Separate measured from estimated positions.** Frames whose position comes from gap filling must be flagged and excluded from the detection metrics, and reported separately as a coverage figure.
4. **Check failures by eye.** Every trajectory should be reviewed as an overlay on the video; the spot-check images in this report are the format to use.
5. **For 3D pose, use checks that need no 3D ground truth first.** Bone-length variation over time for each player (a reliable estimate keeps this within a few centimetres), agreement between the projected 3D joints and the observed 2D joints, and feet staying on or above the court plane at contact. Then measure joint error on a public sports 3D dataset to show how the model behaves off its training data, and review the worst frames on badminton footage by eye.
6. **Use independent data for learned models.** Evaluate TrackNetV3 and any 3D model on footage that is not part of their training data. The RacketVision badminton clips, if their licence permits, are a candidate; otherwise annotate broadcast footage locally and do not redistribute it.

## Prioritised implementation plan

| Priority | Step | Size | Done when |
| --- | --- | --- | --- |
| 0 (done in this diagnostic) | Fix the first-time job crash; add its regression test; correct the two documentation statements that described the untracked span as fast play | Small | 24 tests pass; a new job completes |
| 1 (done) | Add TrackNetV3 as an optional shuttle detector behind a run setting, with the motion detector kept as the default. There is no automatic fallback: if the weights are missing the pass fails with instructions and leaves the previous results in place. Per-frame positions with confidence and estimated-state marks are stored for the learned detector. | Medium | Both detectors can be run on the same job and compared; per-frame positions carry a confidence. Results are in the validation report under "Optional learned detector (TrackNetV3)". |
| 2 | Store per-frame shuttle positions (original timestamps, confidence, state) and derive flights from them; replace the fixed six-detection rule with confidence-based gap handling; mark filled-in positions as estimated. (Step 1 did this for the learned detector only; the motion detector still uses the six-detection rule.) | Medium | Flights are complete across net play and lifts on the test clip |
| 3 | Add a trajectory stage that joins fragments using the court calibration and shuttle physics, and uses racket and wrist motion from the pose data to place contact moments | Medium–large | Contact times agree with manual marks within two frames on the benchmark |
| 4 | Build the manual benchmark and publish detection and contact metrics, including on footage with smashes; then decide the default detector | Medium | A validation section with numbers per speed band |
| 5 | Add the 3D lifting stage as an estimate with uncertainty, the bone-length and ground-contact constraints, and an overlay that shows uncertainty | Large | Bone-length and projection checks pass on the benchmark; no accuracy claim is made without ground truth |
| 6 | Shot recognition on top of reliable trajectories and racket positions | Large | Depends on steps 3 and 5 |

## Open items

- Verify the sports covered by SportsPose, and search for a 3D badminton pose dataset; none was found in the sources reachable in this session.
- Read TrackNetV6 (a 2026 multi-sport tracking framework) and LiteTrack (a 2026 real-time badminton trajectory method) once their full texts are accessible.
- Measure behaviour on a confirmed smash. Neither clip used here contains one.
- The diagnostic was run on one camera angle from one match. Other angles, lighting and courts have not been tested.
- No 3D model was run. The 3D section rests on published benchmarks and on reasoning, not on measurements from this footage.

## Sources

- TrackNetV3 repository, weights, licence and reported metrics: https://github.com/qaz812345/TrackNetV3
- TrackNetV3 paper (ACM MMSports 2023): https://dl.acm.org/doi/10.1145/3595916.3626370
- AthletePose3D paper (CVPR workshop 2025): https://arxiv.org/abs/2503.07499 and https://github.com/calvinyeungck/AthletePose3D
- RacketVision benchmark (2025): https://arxiv.org/html/2511.17045v2
- ProPose: Probabilistic 3D Human Pose Estimation (AAAI 2025): https://ojs.aaai.org/index.php/AAAI/article/view/32345
- AugLift: Uncertainty-Aware Depth Descriptors (2025): https://arxiv.org/html/2508.07112v3
- SportsPose (CVPR workshop 2023): https://christianingwersen.github.io/SportsPose
- LiteTrack (Expert Systems with Applications, DOI 10.1016/j.eswa.2026.135249): title confirmed through Crossref; full text not read
- TrackNetV6 (ACM 2026, DOI 10.1145/3805622.3810690): title seen in search results; full text not read
- Test footage: https://github.com/yo-WASSUP/Good-Badminton (Apache-2.0 repository; the footage is not redistributed with this project)
