# EightCount

When I learn choreography, I want to know where to restart practice. Did I bend my elbow differently, or did I hit the same pose a beat later? EightCount lines up two recordings and separates the joint-angle difference from the difference in timestamps.

**Local demo** · Load a reference and a practice take. Use the slider to step through paired frames with skeleton overlays. Select a revisit button to jump to a large angle difference. Positive offsets mean the practice pose came later. Start with a single dancer, a fixed camera, constant frame rate and matching start and end poses.

## Run locally

Tested on Apple Silicon with Python 3.12 and Node 22.23. Use a browser-compatible H.264 MP4 or WebM. MOV support depends on codecs. Run from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
curl -fLsS https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task -o pose.task
echo "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a  pose.task" | shasum -a 256 -c -
npm ci
npm run build
pytest -q
uvicorn app:app --host 127.0.0.1
```

Open [the studio](http://127.0.0.1:8000). Rebuild after frontend changes. The [Google BlazePose model card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf) lists Apache 2.0. Download the pretrained Lite model separately. No training or API account is required.

## Architecture

```text
React + TypeScript (Vite) → multipart POST /compare → FastAPI temporary files
  ↑                                                   ↓
paired videos + SVG ← typed JSON ← NumPy alignment ← OpenCV + MediaPipe
```

- Uploads use fields `reference` and `practice`, optional `mirror` and integer `hz` (2–8). Each file is limited to 64 MiB and 90 seconds. OpenCV estimates time from frame index and nominal fps and scales the longest side to at most 960 pixels.
- MediaPipe tracks one person with 33 landmarks. Each shoulder, elbow, hip or knee angle needs three points with visibility and presence ≥ 0.5. Require four of eight angles per frame. Aspect correction and normalized dot products remove uniform scale and translation. Swap left and right features for mirrored practice. The displayed videos retain their original orientation.
- Dynamic time warping minimizes summed mean absolute angle errors in degrees over a monotone path. At least two shared angles are required per pair. A match may repeat either frame, so tempo changes need not increase angle differences. Traceback returns timestamps and the joint with the largest difference. The chart follows path steps, so its horizontal axis is uneven in time. Revisit suggestions select local high differences separated by more than a second. These are cues to inspect, never a measure of ability.
- Exact alignment uses O(nm) time and space, bounded to roughly 721 frames per take. A narrower search window could save work but exclude valid large tempo shifts.

## Reproduce the evaluation

The fixture is [W. K. L. Dickson’s Annabelle Serpentine](https://commons.wikimedia.org/wiki/File:Annabelle_Serpentine.ogv), an 1894 public-domain dance film from Edison. The benchmark reads Ogg directly through OpenCV. Browser uploads use the formats above.

```sh
curl -fLsS https://upload.wikimedia.org/wikipedia/commons/3/34/Annabelle_Serpentine.ogv -o /tmp/annabelle.ogv
python benchmark.py /tmp/annabelle.ogv
```

One unique clip, one untimed 4 Hz warm-up, then one run per setting on macOS 15.4 arm64. Timings include decoding and model creation through cleanup, excluding upload, alignment and UI. Peak process RSS including warm-up was 199,098,368 bytes on macOS. See [raw results](results.json).

| Samples/s requested | Frames sampled | Usable poses | Coverage | Seconds | Samples processed/s |
|---|---:|---:|---:|---:|---:|
|4|145|47|32.4%|1.86|78.00|
|8|289|79|27.3%|3.81|75.95|

Higher sampling found more poses but a smaller usable fraction. Coverage was low on this archival footage. No ground truth for pose accuracy was available. A separate FastAPI TestClient smoke check passed the same clip transcoded with OpenCV to MP4 into both fields at 4 Hz and returned HTTP 200 with 34 matched pairs. Different encodings can affect detection.

All 15 automated tests passed, covering geometry, confidence, mirroring, time shifts, tempo, validation and a stubbed API response. The TypeScript production build passed. The synthetic benchmark shifts timestamps of 40 identical feature vectors in sequence by −0.5, +0.25 and +1 s and recovers all offsets with zero maximum error. This checks timestamp arithmetic. A separate test inserts a repeated starting pose and checks recovered lag. A local headless Chrome run loaded two VP8 WebM copies of the same film, posted to the real endpoint, and scrubbed both previews to 10.68 seconds. The screenshot shows this self-comparison at 6 Hz. Codec changes affect coverage. Independent dancer pairs still need validation.

![Paired WebM previews and synchronized pose overlays on the public-domain Edison film](docs/studio.png)

## Privacy and limits

Use only trusted recordings with permission on localhost. FastAPI parses multipart uploads before size checks. Temporary copies are deleted on request completion and pose data stays in page memory until reset or close. Keep the server private. Public deployment would require authentication, request limits before parsing and isolated decoding.

Skipped frames can hide long gaps. Repeated moves can align ambiguously, and forced endpoint matches make trimming important. Perspective, out-of-plane rotation, proportions, variable frame rates and occlusion can distort results. Next steps include explicit missing-time bands, timestamp-aware decoding and paired recordings with manually labeled beats.
