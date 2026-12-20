# EightCount interview guide

## Start with a dancer's question

Imagine a teacher raises an arm on count three. You reach the same position half a second later. Pause both videos at the same timestamp and your arms look different. Pause each video at the top of the reach and you can compare your elbows fairly. Both comparisons tell you something useful.

**A short explanation to practice**

> I wanted to find the few seconds of choreography worth replaying. EightCount tracks one person per video, turns body landmarks into joint angles, then lines up similar poses in order. I can scrub paired frames and see both how far the angles differ and when each pose happened. I measured processing on an archival dance film. Its low usable-frame rate showed why I need to expose missing evidence to dancers.

Keep the distinction between a cue and a verdict. The model sees positions in a camera image. It cannot hear a beat, know the choreographer's intention or evaluate expression, energy or artistry. A timing offset includes any difference in when the recordings started.

## Trace one request

Read [main.tsx](../main.tsx), [app.py](../app.py) and [engine.py](../engine.py) in that order.

1. **Choose two clips.** React stores which result and frame pair the user selected. Object URLs let the browser preview local files. TypeScript describes fields consumed by the interface. Vite builds static assets served by the same FastAPI process, which keeps setup to one server.
2. **Send the clips.** The browser packages reference, practice, sampling rate and mirror setting as multipart form data. The local server receives one POST to `/compare`. A single request lets both clips share a lifecycle. The interface disables controls during processing. Long jobs would benefit from progress updates and cancellation.
3. **Check and decode.** FastAPI checks input fields. The application checks extension, reported size and container signature, writes fixed names in a temporary directory and opens the files with OpenCV's FFmpeg backend. OpenCV inspects frame rate, pixel count and duration. A supported container can still contain a codec the browser cannot play.
4. **Sample.** For constant-rate video, frame 45 at 30 frames per second occurs at 1.5 seconds. At 4 Hz the sampler takes the first frame at or after each quarter-second boundary. It advances through the source and retrieves selected images. Resizing to a maximum side of 960 pixels bounds the image passed to inference. OpenCV supplies BGR channel order, so the code converts it to RGB.
5. **Extract and compare.** A fresh MediaPipe video tracker per clip receives increasing millisecond timestamps. Separate trackers prevent the second dancer from inheriting the first track. NumPy turns usable landmarks into angles and computes differences. The alignment returns pairs of array indices.
6. **Display.** Pydantic checks the response structure. Each clip includes frames, timestamps, points, angles and processing statistics. A path entry identifies reference index `i`, practice index `j`, mean gap, most different joint and signed offset. The slider picks an entry, seeks each local video and draws lines using SVG. The chart advances by aligned pairs, so equal horizontal distances can represent unequal time intervals.

For example, a reference time of 2.00 s and a practice time of 2.25 s produce a +0.25 s offset. A 12° mean gap is a separate quantity. The largest single joint difference can exceed 12°. The revisit buttons favor large differences and suppress nearby candidates. A camera glitch can produce a large difference too.

## Computer vision from the ground up

Computer vision extracts useful structure from images. Pose estimation predicts locations of body landmarks such as a shoulder or wrist. Google trained the [BlazePose model](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf) in advance. EightCount runs **inference**, which means applying those learned weights to new images. It supplies no training labels and changes no weights. The engineering contribution is the pipeline, feature representation, alignment, review interface and evaluation.

The Lite model keeps local setup manageable. Video mode can use previous frames to help track the person. The application keeps 33 triples per retained frame, each containing normalized x, normalized y and the smaller of visibility and presence. These model signals help screen uncertain points. A value of 0.8 carries no demonstrated guarantee of 80% location accuracy.

### Turn three landmarks into one angle

Take shoulder A, elbow B and wrist C. Draw two arrows starting at the elbow. Their coordinates are u = A − B and v = C − B. For vectors (x,y) and (s,t) the dot product is xs + yt. Divide by the product of arrow lengths, giving the cosine of the angle between them. Apply inverse cosine and convert radians to degrees.

- If A = (0,1), B = (0,0) and C = (2,0), the dot product is zero. The angle is 90°.
- Shift all points by ten pixels. Subtracting the elbow cancels the shift. Double all distances. The numerator and denominator both grow by four, leaving the angle unchanged.
- MediaPipe normalizes x by width and y by height. Multiplying x by width/height expresses both coordinates in units of image height. Without this correction a wide image would distort angles.
- Almost zero arrow length makes direction unreliable. Return a missing value. Clamp the cosine to [−1,1] before inverse cosine to absorb floating-point rounding.

The feature vector alternates left and right for elbows, shoulders, hips and knees. Mirroring swaps each adjacent pair. In binary, toggling the lowest bit with `i ^ 1` maps 0 to 1, 1 to 0, 2 to 3 and so on. The original skeleton stays on the original video. Unsigned angles discard some directional information. A bent limb pointing in two different directions may produce the same angle.

Every landmark in a joint must pass both 0.5 thresholds. A retained frame needs at least four valid angles. Each comparison requires two shared angles. Two frames can each have four yet share none. Too few frames or an impossible path yields a validation error. Skipping uncertain frames avoids inventing positions, but gaps can hide mistakes and pairs with few common angles can look deceptively similar.

## Dynamic time warping by hand

A time series is a sequence of observations in order. Dynamic time warping (DTW) allows consecutive observations from one series to match the same observation in the other. It preserves order while allowing a pose to last longer.

Consider one angle repeated across all eight features for simplicity. The reference is [30, 60, 90]. Practice is [30, 30, 60, 90]. Here are **accumulated** costs in degrees.

| Reference / practice | 30 | 30 | 60 | 90 |
|---|---:|---:|---:|---:|
| 30 | 0 | 0 | 30 | 90 |
| 60 | 30 | 30 | 0 | 30 |
| 90 | 90 | 90 | 30 | 0 |

At each cell compute d, the mean absolute difference over shared valid angles. Absolute values prevent positive and negative differences from cancelling. A mean keeps the units interpretable when the number of available angles varies.

```text
D[0,0] = 0
D[0,j] = D[i,0] = infinity for positive i and j
D[i,j] = d(i,j) + min(D[i−1,j−1], D[i−1,j], D[i,j−1])
```

An invalid cell stays infinite. Each possible path into a cell must come through one of those three neighbors. Replacing a more expensive prefix by a cheaper one leaves the same future choices, so keeping the cheapest prefix is sufficient. This is dynamic programming. Store the winning direction, favoring a diagonal on ties. Walk backward from the bottom right, then reverse. The zero-based result is (0,0), (0,1), (1,2), (2,3). With one second per observation the last two matches each have a +1 s offset and zero angular gap.

**Why this choice?** Matching by clock alone penalizes held poses. A single global time shift cannot handle slowing down halfway through. DTW can, although repeated phrases can generate several equally plausible paths. The algorithm minimizes total angular cost. It has no explicit penalty for large timing differences. It also forces endpoints to match. Trim both clips to the same phrase.

### Complexity and scale

Let F be decoded source frames, S sampled frames, n and m retained frames and K = 8 features. At fixed resolution with a fixed model, extraction advances through F frames and makes at most S inference calls. It streams images and retains landmark data proportional to the number of usable frames. The matching stage takes O(nmK) time and O(nm) table space plus features and a row of temporary differences. Backtracking takes O(n+m).

At 90 seconds and 8 Hz there are at most 721 scheduled samples per clip including time zero. Two 722 × 722 tables storing eight-byte costs and one-byte directions use about 4.48 MiB combined. That calculation excludes the interpreter, decoder, model and other arrays. Full search is practical under these limits. A narrow band around a scaled diagonal would reduce work but could reject legitimate tempo differences. Rolling cost rows alone would lose the information needed to reconstruct a review path. Keep a compact direction table if using rolling rows.

## Evidence an interviewer can reproduce

Follow the [setup and benchmark commands](../README.md), then compare [benchmark.py](../benchmark.py) with [results.json](../results.json). One unique public-domain film, [Annabelle Serpentine](https://commons.wikimedia.org/wiki/File:Annabelle_Serpentine.ogv), was processed after a full 4 Hz warm-up on macOS 15.4 arm64.

| Sampling | Selected | Usable | Coverage | Elapsed | Selected / elapsed |
|---|---:|---:|---:|---:|---:|
| 4 Hz | 145 | 47 | 32.4% | 1.859 s | 78.00/s |
| 8 Hz | 289 | 79 | 27.3% | 3.805 s | 75.95/s |

The wall clock runs from opening the clip through releasing capture, including model creation. The denominator for coverage is selected frames, including any unsuccessful retrieval. Processing throughput differs from the requested sample frequency. The timings exclude uploading, DTW and browser review. Process peak resident memory was 199,098,368 bytes on macOS across the benchmark including warm-up. This is a process high-water mark, so it cannot isolate model memory.

The second setting found more usable poses with a smaller fraction passing. One run per rate on the same clip cannot establish a speedup, explain the coverage difference or demonstrate generalization. A separate MP4 self-comparison through FastAPI TestClient returned HTTP 200 and 34 pairs. Different encodings can change which frames survive. There is no labeled pose accuracy estimate.

**Synthetic controls.** The benchmark gives identical sequences of 40 poses timestamp shifts of −0.50, +0.25 and +1.00 seconds. Maximum absolute offset error was zero for each. Since alignment uses angles, adding a constant to timestamps leaves its choices unchanged. This primarily tests arithmetic. The repeated-start and stretched-sequence unit tests exercise actual path changes.

**Testing strategy.** The 15 passing [pytest cases](../test_engine.py) separate pure geometry and path behavior from upload validation and a stubbed extraction response. A production TypeScript build checks compilation. The real-video smoke test exercises model loading and decoding. None of those checks can establish that a dancer finds the chosen sections useful.

**Next study.** Collect consented pairs at different tempos and camera angles. Have two people independently mark the same movement events. Compare predicted practice timestamps against their annotations, reporting median and 95th percentile absolute error alongside unmatched events and annotator disagreement. Split by dancer before tuning thresholds. Randomize sampling-rate order and repeat runs on the same hardware. Also measure whether dancers locate a self-identified problem section faster than with manual scrubbing.

## Privacy and failure modes

Use trusted clips and bind the service to localhost. The model runs locally. Temporary copies are removed when the request scope exits, including ordinary exceptions. Object URLs and response data exist in browser memory. Pose traces can reveal movement patterns. Keep them out of logs and version control. File extensions and header checks cannot prove a file is safe. Multipart parsing happens before the application size check. A public service would need early request limits, isolated decoding, authentication, rate limits and a retention policy.

Loose clothing, turns, camera tilt, limb proportions and occlusion can distort projected angles. Variable frame rates break the simple index/fps clock. A future decoder could read presentation timestamps. Multiple people risk tracker identity changes. Display gaps in tracking explicitly before offering stronger feedback.

## Practice questions and sample answers

**Why use a pretrained model?** “I needed consistent landmark predictions to study timing. Training would require labeled images and an independent evaluation set. I used the existing model and tested the transformations I controlled.”

**Why use Python and a separate interface?** “OpenCV and MediaPipe handle decoding and pose tracking in Python. NumPy lets me calculate a row of distances at once. FastAPI validates the boundary. React makes it easy to use a single selected pair to update both videos, the graph and the labels.”

**How could a low gap be misleading?** “Two shared angles can agree while the rest are missing. A repeated movement can align with the wrong repetition. I would show shared-joint counts and flag long gaps alongside each match.”

**How would you diagnose slow comparisons?** “Time parsing, decoding, inference, alignment and serialization separately. Compare short and long clips. Quadratic growth in alignment calls for a band or lower sampling. If inference dominates, measure the coverage trade-off before reducing resolution.”

**Would you call this real-time?** “The measurement covered offline extraction on one archival film. The app waits for both clips before tracing the full path. A live product needs an online alignment method and end-to-end latency measurements.”

## Exercises without AI

1. Recalculate the DTW table with the last practice angle changed to 75°. Trace the path and verify the final gap is 15°.
2. Draw a right triangle on a 1920 × 1080 frame. Normalize the coordinates, calculate the angle with and without aspect correction and explain the difference.
3. Write a test where both frames pass the four-angle threshold yet no shared angles exist. Predict the exception before running it.
4. Implement a two-row cost-only DTW function. Compare its final cost against the sum of returned gaps for randomly generated complete sequences. Explain why it cannot populate the slider by itself.
5. Record two short consented takes with a deliberate pause. Annotate three events before checking the app. Report the signed timing errors and any missing event. Explain one failure without assuming the dancer made a mistake.
