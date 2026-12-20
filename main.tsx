import { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
type Frame = { t: number; points: number[][] };
type Clip = {
  frames: Frame[];
  sampled: number;
  usable: number;
  seconds: number;
  throughput: number;
};
type Pair = {
  i: number;
  j: number;
  gap: number;
  offset: number;
  joint: number;
};
type Result = { reference: Clip; practice: Clip; path: Pair[] };
const names = [
  "Left elbow",
  "Right elbow",
  "Left shoulder",
  "Right shoulder",
  "Left hip",
  "Right hip",
  "Left knee",
  "Right knee",
];
function Panel({
  name,
  clip,
  index,
}: {
  name: string;
  clip?: Clip;
  index?: number;
}) {
  const [url, set] = useState("");
  const [unsupported, warn] = useState(false);
  const ref = useRef<HTMLVideoElement>(null);
  const frame = clip?.frames[index ?? 0];
  useEffect(() => () => URL.revokeObjectURL(url), [url]);
  useEffect(() => {
    if (frame && ref.current) {
      ref.current.pause();
      ref.current.currentTime = frame.t;
    }
  }, [frame]);
  const p = frame?.points;
  return (
    <section>
      <label>
        {name}
        <input
          required
          type="file"
          name={name}
          accept=".mp4,.mov,.webm"
          onChange={(e) =>
            set(
              e.target.files?.length
                ? URL.createObjectURL(e.target.files[0])
                : "",
            )
          }
        />
      </label>
      {url && unsupported && (
        <p role="alert">Preview unavailable. Try H.264 MP4 or VP8 WebM for video overlays.</p>
      )}
      {url && (
        <div className="preview">
          <video onError={() => warn(true)} onLoadedMetadata={() => warn(false)} ref={ref} controls={!frame} muted playsInline src={url} />
          {p && !unsupported && (
            <svg viewBox="0 0 100 100" preserveAspectRatio="none">
              {[
                [11, 12],
                [11, 13],
                [13, 15],
                [12, 14],
                [14, 16],
                [11, 23],
                [12, 24],
                [23, 24],
                [23, 25],
                [25, 27],
                [24, 26],
                [26, 28],
              ].map(
                ([a, b]) =>
                  Math.min(p[a][2], p[b][2]) >= 0.5 && (
                    <line
                      key={a + "-" + b}
                      x1={100 * p[a][0]}
                      y1={100 * p[a][1]}
                      x2={100 * p[b][0]}
                      y2={100 * p[b][1]}
                      stroke="#ceff64"
                      strokeWidth=".8"
                    />
                  ),
              )}
            </svg>
          )}
        </div>
      )}
      {clip && frame && (
        <p>
          <strong>{frame.t.toFixed(2)} s</strong> · {clip.usable}/{clip.sampled}{" "}
          clear poses · {clip.seconds.toFixed(1)} s processing ·{" "}
          {clip.throughput.toFixed(1)} samples/s
        </p>
      )}
    </section>
  );
}
function Studio() {
  const [r, result] = useState<Result>(),
    [i, seek] = useState(0),
    [busy, loading] = useState(false),
    [msg, error] = useState("");
  const pair = r?.path[i];
  const worst = r?.path
    .map((p, k) => ({ ...p, k }))
    .sort((a, b) => b.gap - a.gap)
    .filter((p, k, all) =>
      all
        .slice(0, k)
        .every(
          (q) =>
            Math.abs(r.reference.frames[p.i].t - r.reference.frames[q.i].t) > 1,
        ),
    )
    .slice(0, 3);
  return (
    <main>
      <header>
        ⑧ EightCount <small>LOCAL PRACTICE STUDIO</small>
      </header>
      <h1>
        Find your <em>timing.</em>
      </h1>
      <p>
        Choose two full-body clips of the same phrase. Up to 90 s and 64 MiB
        each. Videos stay on this computer.
      </p>
      <form
        onChange={() => {
          result(undefined);
          error("");
        }}
        onSubmit={async (e) => {
          e.preventDefault();
          const body = new FormData(e.currentTarget);
          loading(true);
          error("");
          result(undefined);
          try {
            const response = await fetch("/compare", { method: "POST", body });
            const data = await response.json();
            if (!response.ok)
              throw Error(
                typeof data.detail === "string"
                  ? data.detail
                  : "Check your settings.",
              );
            seek(0);
            result(data);
          } catch (e) {
            error(e instanceof Error ? e.message : "Check server.");
          } finally {
            loading(false);
          }
        }}
      >
        <fieldset disabled={busy}>
          <div className="grid">
            <Panel name="reference" clip={r?.reference} index={pair?.i} />
            <Panel name="practice" clip={r?.practice} index={pair?.j} />
          </div>
          <footer>
            <label>
              Samples/sec{" "}
              <select name="hz" defaultValue="6">
                {[2, 4, 6, 8].map((n) => (
                  <option key={n}>{n}</option>
                ))}
              </select>
            </label>
            <label>
              <input type="checkbox" name="mirror" /> Swap practice sides
            </label>
            <button>{busy ? "Tracking poses…" : "Compare clips →"}</button>
          </footer>
        </fieldset>
      </form>
      <div role="alert">{msg}</div>
      {r && pair && (
        <section>
          <h2>
            {pair.gap.toFixed(1)}° mean joint difference ·{" "}
            {pair.offset.toFixed(2)} s timing offset
          </h2>
          {pair.gap > 0 && <>Largest difference at {names[pair.joint].toLowerCase()} (reference side). </>}
          Positive timing means the matched practice pose comes later.
          <div className="chart">
            {r.path.map((p, k) => (
              <span
                key={k}
                style={{
                  height: Math.max(2, p.gap / 1.8) + "%",
                  background: k === i ? "white" : "",
                }}
              />
            ))}
          </div>
          <input
            aria-label="Aligned frame"
            type="range"
            min={0}
            max={r.path.length - 1}
            value={i}
            onChange={(e) => seek(+e.target.value)}
          />
          <p>
            Scrub through aligned poses. Taller bars mean larger differences
            (0–180°).
          </p>
          {pair && worst?.[0]?.gap === 0 ? "No measured angle differences" : "Revisit "}
          {worst?.filter((p) => p.gap > 0).map((p) => (
            <button key={p.k} onClick={() => seek(p.k)}>
              {r.reference.frames[p.i].t.toFixed(2)}s · {p.gap.toFixed(1)}°
            </button>
          ))}
        </section>
      )}
      <p>
        Clear poses need four joint angles with landmark visibility and presence
        ≥ 50%. Missing poses are skipped. Camera angle, loose clothing and
        occlusion can change these measurements. This tool cannot judge dance
        ability.
      </p>
    </main>
  );
}
createRoot(document.getElementById("root")!).render(<Studio />);
