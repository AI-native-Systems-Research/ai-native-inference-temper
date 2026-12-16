import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  ArrowDownToLine,
  ArrowRight,
  Check,
  ChevronDown,
  CircleAlert,
  Cpu,
  FlaskConical,
  GitCommitHorizontal,
  Layers3,
  LockKeyhole,
  Pause,
  PanelLeftClose,
  PanelLeftOpen,
  Play,
  Radio,
  RotateCcw,
  Terminal,
  WifiOff,
} from "lucide-react";
import "@fontsource/ibm-plex-sans/400.css";
import "@fontsource/ibm-plex-sans/500.css";
import "@fontsource/ibm-plex-sans/600.css";
import "@fontsource/ibm-plex-mono/400.css";
import "./style.css";
import {
  CandidateReview,
  ResearchChat,
  CodingTraffic,
} from "./ResearchControls";

type Obj = Record<string, any>;
type Particle = {
  id: string;
  path: string;
  side: string;
  shadow: boolean;
  time: number;
};
const n = (value: number | null | undefined, digits = 1) =>
  value == null || !Number.isFinite(value)
    ? "—"
    : value.toLocaleString(undefined, {
        maximumFractionDigits: digits,
        minimumFractionDigits: digits,
      });
const short = (s?: string) => (s ? s.slice(0, 8) : "Not loaded");
const requestMotionMs = 1800;

function RequestParticle({ particle }: { particle: Particle }) {
  const path = useRef<SVGPathElement>(null);
  const dot = useRef<SVGCircleElement>(null);
  useEffect(() => {
    if (!path.current || !dot.current) return;
    const route = path.current,
      circle = dot.current;
    const length = route.getTotalLength(),
      started = performance.now();
    let frame = 0;
    const move = (now: number) => {
      const fraction = Math.min(1, (now - started) / requestMotionMs);
      const point = route.getPointAtLength(fraction * length);
      circle.setAttribute("cx", String(point.x));
      circle.setAttribute("cy", String(point.y));
      circle.style.visibility = fraction < 1 ? "visible" : "hidden";
      if (fraction < 1) frame = requestAnimationFrame(move);
    };
    frame = requestAnimationFrame(move);
    return () => cancelAnimationFrame(frame);
  }, [particle.id, particle.path]);
  return (
    <g aria-hidden="true">
      <path ref={path} d={particle.path} fill="none" stroke="none" />
      <circle
        ref={dot}
        className={`particle ${particle.shadow ? "shadow" : ""}`}
        data-request-id={particle.id}
        data-gpu={particle.side}
        r={particle.shadow ? 4.5 : 6.5}
        fill={particle.side === "a" ? "#2864c5" : "#087f8c"}
        stroke="white"
        strokeWidth="1.2"
        style={{ visibility: "hidden" }}
      />
    </g>
  );
}
const terminal = (p: string) =>
  [
    "complete",
    "aborted",
    "failed",
    "inconclusive",
    "baseline_unresolved",
  ].includes(p);
const phaseLabel = (p: string) =>
  p?.endsWith("_warmup")
    ? "Warming up · measurement pending"
    : p?.startsWith("canary_")
      ? `Canary ${p.split("_")[1]}%`
      : (
          {
            aa: "Baseline comparison",
            queued: "Waiting for GPUs",
            aa_confirmation: "Confirming baseline consistency",
            baseline_hold: "Baseline investigation on hold",
            baseline_unresolved: "Baseline needs investigation",
            preparing: "Preparing candidate",
            awaiting_approval: "Awaiting your approval",
            replacing: "Replacing baseline",
            calibrating: "Validating headroom",
            complete: "Rollout complete",
            inconclusive: "More evidence needed",
            research: "Research in progress",
            baseline: "Starting baseline",
            shadow: "Shadow validation",
            verifying: "Final verification",
            aborted: "Rollout aborted",
            failed: "Needs attention",
          } as Obj
        )[p] || "Starting";

function App() {
  const [runsOpen, setRunsOpen] = useState(() => {
    try {
      return localStorage.getItem("canary-runs-open") !== "false";
    } catch {
      return true;
    }
  });
  const [activeRun, setActiveRun] = useState<string | null>(() =>
    new URLSearchParams(window.location.search).get("run"),
  );
  const [followLatest, setFollowLatest] = useState(
    () => !new URLSearchParams(window.location.search).has("run"),
  );
  const [catalog, setCatalog] = useState<Obj | null>(null);
  const apiPath = (path: string) =>
    path + (activeRun ? `?run=${encodeURIComponent(activeRun)}` : "");
  const [state, setState] = useState<Obj | null>(null),
    [connected, setConnected] = useState(false),
    [auth, setAuth] = useState(false),
    [token, setToken] = useState("");
  const [error, setError] = useState(""),
    [tab, setTab] = useState("overview"),
    [researchTab, setResearchTab] = useState("research"),
    [particles, setParticles] = useState<Particle[]>([]),
    [events, setEvents] = useState<Obj[]>([]),
    [now, setNow] = useState(Date.now());
  useEffect(() => {
    let live = true;
    const refresh = async () => {
      try {
        const response = await fetch("/api/runs");
        if (!response.ok) return; // Single-run servers retain their existing UI.
        const value = await response.json();
        if (!live) return;
        setCatalog(value);
        if (followLatest && value.default_run) setActiveRun(value.default_run);
      } catch {}
    };
    refresh();
    const timer = setInterval(refresh, 3000);
    return () => {
      live = false;
      clearInterval(timer);
    };
  }, [followLatest]);
  function selectRun(id: string) {
    setFollowLatest(false);
    setActiveRun(id);
    window.history.replaceState(null, "", `?run=${encodeURIComponent(id)}`);
  }
  useEffect(() => {
    let live = true;
    setState(null);
    setEvents([]);
    setParticles([]);
    setConnected(false);
    const refresh = () =>
      fetch(apiPath("/api/state"))
        .then(async (r) => {
          if (r.status === 401) {
            setAuth(true);
            return;
          }
          if (!r.ok) throw Error("Unable to read run state");
          const s = await r.json();
          if (live) {
            setState(s);
            setAuth(false);
          }
        })
        .catch(() => {});
    refresh();
    const poll = setInterval(refresh, 1500);
    const source = new EventSource(apiPath("/api/events"));
    source.onopen = () => setConnected(true);
    source.onerror = () => {
      setConnected(false);
      setParticles([]);
    };
    source.addEventListener("snapshot", (event) => {
      const s = JSON.parse((event as MessageEvent).data);
      if (live) setState(s);
    });
    source.addEventListener("update", (event) => {
      if (!live) return;
      const e = JSON.parse((event as MessageEvent).data);
      setEvents((old) => [e, ...old].slice(0, 70));
      if (
        ["request_dispatched", "direct_request_dispatched"].includes(e.type)
      ) {
        setParticles((old) =>
          [
            ...old,
            ...(e.sides || [e.gpu]).map((side: string) => ({
              id: `${e.id}-${side}`,
              path:
                side === "a"
                  ? "M 107 187 L 312 187 Q 340 187 365 146 L 410 80 Q 428 64 454 64 L 640 64"
                  : "M 107 187 L 312 187 Q 340 187 365 229 L 410 303 Q 428 319 454 319 L 640 319",
              side,
              shadow: e.type === "request_dispatched" && side !== e.selected,
              time: Date.now(),
            })),
          ].slice(-36),
        );
      }
      if (
        (e.type === "first_token" && e.selected) ||
        (e.type === "direct_request_completed" && e.success)
      ) {
        setParticles((old) =>
          [
            ...old,
            {
              id: `return-${e.id}`,
              path:
                e.gpu === "a"
                  ? "M 640 90 L 465 90 Q 440 90 417 120 L 365 186 Q 340 216 310 216 L 110 216"
                  : "M 640 345 L 465 345 Q 430 345 405 316 L 365 239 Q 345 216 310 216 L 110 216",
              side: e.gpu,
              shadow: false,
              time: Date.now(),
            },
          ].slice(-36),
        );
      }
    });
    const timer = setInterval(() => {
      setNow(Date.now());
      setParticles((old) =>
        old.filter((p) => Date.now() - p.time < requestMotionMs + 400),
      );
    }, 300);
    return () => {
      live = false;
      clearInterval(poll);
      clearInterval(timer);
      source.close();
    };
  }, [activeRun]);
  async function interact(action: string, body: Obj) {
    const response = await fetch(apiPath("/api/" + action), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Request failed");
  }
  async function control(action: string) {
    setError("");
    try {
      const r = await fetch(apiPath("/api/control/" + action), {
        method: "POST",
      });
      const d = await r.json();
      if (!r.ok) throw Error(d.error);
      const s = await fetch(apiPath("/api/state"));
      setState(await s.json());
    } catch (e) {
      setError(String(e));
    }
  }
  async function login(e: React.FormEvent) {
    e.preventDefault();
    const r = await fetch("/api/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ token }),
    });
    if (r.ok) window.location.reload();
    else setError("That token does not match this run.");
  }
  if (auth)
    return (
      <div className="login">
        <div className="brandmark">
          <Radio />
        </div>
        <h1>Open your experiment</h1>
        <p>
          Paste your dashboard access token. It stays in your browser session.
        </p>
        <form onSubmit={login}>
          <label htmlFor="token">Run access token</label>
          <input
            id="token"
            type="password"
            value={token}
            onChange={(e) => setToken(e.target.value)}
            autoComplete="off"
          />
          <button className="primary" type="submit">
            Connect to run <ArrowRight size={16} />
          </button>
        </form>
        {error && <p role="alert">{error}</p>}
      </div>
    );
  if (!state)
    return (
      <div className="loading">
        <Radio size={32} />
        <h1>Canary lab</h1>
        <p>
          {catalog?.error ||
            (catalog && !catalog.runs.length
              ? "Waiting for LSF runs to become available…"
              : "Connecting to the experiment…")}
        </p>
      </div>
    );
  const s = state,
    m = s.metrics,
    research = s.research || {},
    gate = s.gate,
    done = terminal(s.phase),
    isSim = s.mode === "simulated",
    recorded = s.mode === "recording";
  const canControl = !done && !recorded && (!s.hub || s.hub.production_live);
  const batchResearch = research.compute === "cpu";
  const stagePhase = s.phase.replace(/_warmup$/, "");
  const stage =
    s.phase === "complete"
      ? 6
      : stagePhase === "replacing" || stagePhase === "verifying"
        ? 5
        : s.phase.startsWith("canary")
          ? 4
          : stagePhase === "shadow"
            ? 3
            : s.phase === "preparing"
              ? 2
              : ["research", "awaiting_approval"].includes(s.phase)
                ? 1
                : 0;
  const gain = m?.gain;
  const aaWindow =
    s.metrics_window?.kind === "baseline" || s.metrics_window?.phase === "aa";
  const investigation = s.baseline_check;
  const warming = s.warmup?.status === "warming" && !done;
  const startingServing =
    !done &&
    !s.serving &&
    ["starting", "baseline", "calibrating", "aa"].includes(s.phase);
  const allocatedServingCards = ["a", "b"].filter(
    (side) => s.gpus?.[side]?.uuid,
  ).length;
  const servingAllocation = s.hub?.jobs?.production
    ? `2 × ${s.hardware?.label || "matching GPUs"} · ${s.hub.jobs.production.status === "RUN" ? "allocated" : s.hub.jobs.production.status}`
    : allocatedServingCards
      ? `${allocatedServingCards} × ${s.hardware?.label || "matching GPUs"} · allocated`
      : "not requested";
  const pairedWarmup = warming && !s.warmup.gpu;
  const parallelWarmup =
    pairedWarmup ||
    (warming &&
      (startingServing || s.phase === "calibrating") &&
      s.readiness_traffic?.a &&
      s.readiness_traffic?.b);
  const warmTarget = s.warmup?.target || "";
  const warmPurpose =
    warmTarget === "aa"
      ? "Baseline comparison · A/A"
      : warmTarget === "aa_confirmation"
        ? "Investigating baseline mismatch"
        : warmTarget.startsWith("calibration_")
          ? "Capacity calibration"
          : warmTarget.startsWith("load_")
            ? startingServing
              ? "Engine startup"
              : "New version loaded"
            : warmTarget === "shadow"
              ? "Candidate shadow comparison"
              : warmTarget.startsWith("canary_")
                ? `Canary exposure · ${warmTarget.split("_")[1]}%`
                : warmTarget === "verifying"
                  ? "Final verification"
                  : warmTarget.replaceAll("_", " ");
  const warmReason =
    warmTarget === "aa"
      ? "Preparing matched requests to compare identical baseline code on A and B. The models remain loaded and traffic continues."
      : warmTarget === "aa_confirmation"
        ? "The baseline measurements differed. Extra settling time precedes a fresh confirmation window."
        : warmTarget.startsWith("calibration_")
          ? "Settling at the capacity-check rate before measuring single-GPU headroom. Both cards receive requests concurrently."
          : warmTarget.startsWith("load_")
            ? `Warming the newly loaded engines${s.warmup.offered_rps ? ` at ${n(s.warmup.offered_rps)} requests/s per GPU` : ""}. Measurements start afterward.`
            : "Requests continue flowing. This phase's decision metrics start after the warm-up finishes.";
  const warmElapsed = warming
    ? Math.min(
        s.warmup.seconds,
        recorded
          ? s.warmup.elapsed
          : Math.max(0, now / 1000 - s.warmup.started_at),
      )
    : 0;
  const frozenTrial = research.trials?.find(
    (trial: Obj) => trial.decision === "candidate frozen",
  );
  const publishedNotes =
    research.notes?.filter((note: Obj) => note.status === "published") || [];
  return (
    <div className={`app ${catalog && runsOpen ? "with-run-browser" : ""}`}>
      <header className="topbar">
        {catalog && (
          <button
            className="runs-toggle"
            aria-label={runsOpen ? "Hide runs" : "Show runs"}
            aria-expanded={runsOpen}
            aria-controls="experiment-runs"
            onClick={() => {
              setRunsOpen(!runsOpen);
              try {
                localStorage.setItem("canary-runs-open", String(!runsOpen));
              } catch {}
            }}
          >
            {runsOpen ? (
              <PanelLeftClose size={18} />
            ) : (
              <PanelLeftOpen size={18} />
            )}
            <span>Runs</span>
          </button>
        )}
        <a href="/" className="brand">
          <span className="brandmark">
            <Radio size={22} />
          </span>
          Canary <strong>lab</strong>
        </a>
        <div className="project-label">
          vLLM / {s.runtime === "kubernetes" ? "Kubernetes" : "LSF"} experiments
        </div>
        <div className="connection">
          {connected && (!s.hub || s.hub.connected) ? (
            <span className="live-dot" />
          ) : (
            <WifiOff size={14} />
          )}{" "}
          {s.hub
            ? s.hub.connected
              ? "LSF connected"
              : "LSF disconnected"
            : recorded
              ? "Recorded run"
              : connected
                ? "Connected"
                : "Reconnecting"}
        </div>
        <button
          className="icon-button"
          aria-label="Download report"
          onClick={() => window.location.assign(apiPath("/api/report"))}
        >
          <ArrowDownToLine size={18} />
        </button>
      </header>
      {catalog && runsOpen && (
        <aside
          id="experiment-runs"
          className="run-sidebar"
          aria-label="Experiment runs"
        >
          <div className="run-sidebar-heading">
            <h2>Runs</h2>
            <span>{catalog.runs.length}</span>
          </div>
          <button
            className={`follow-latest ${followLatest ? "following" : ""}`}
            aria-pressed={followLatest}
            onClick={() => {
              setFollowLatest(true);
              window.history.replaceState(null, "", window.location.pathname);
              if (catalog.default_run) setActiveRun(catalog.default_run);
            }}
          >
            <Radio size={15} /> Follow latest{" "}
            {followLatest && <Check size={14} />}
          </button>
          <p className="run-sidebar-hint">
            {followLatest
              ? "New active runs open automatically."
              : "Viewing your selected run."}
          </p>
          {catalog.error && (
            <p className="run-source-error">
              LSF unavailable. Showing saved evidence.
            </p>
          )}
          <nav aria-label="Select a run">
            {catalog.runs.map((run: Obj) => (
              <button
                key={run.id}
                className={`run-option ${s.run_id === run.id ? "selected" : ""}`}
                aria-current={s.run_id === run.id ? "page" : undefined}
                onClick={() => selectRun(run.id)}
                title={run.id}
              >
                <span className="run-option-status">
                  <i className={`run-status-dot ${run.status}`} />
                  {run.status === "running"
                    ? "Running"
                    : run.status === "queued"
                      ? "Queued"
                      : run.status === "finished"
                        ? "Finished"
                        : "Status unknown"}
                </span>
                <strong>
                  {new Date(run.created_at * 1000).toLocaleDateString(
                    undefined,
                    { month: "short", day: "numeric" },
                  )}{" "}
                  ·{" "}
                  {new Date(run.created_at * 1000).toLocaleTimeString(
                    undefined,
                    { hour: "2-digit", minute: "2-digit" },
                  )}
                </strong>
                <span>
                  {run.active_roles.length
                    ? run.active_roles
                        .map((role: string) =>
                          role === "production"
                            ? "Serving"
                            : role === "research_gpu"
                              ? "GPU experiment"
                              : "Research",
                        )
                        .join(" + ")
                    : phaseLabel(run.phase)}
                </span>
                <code>{run.id.slice(-8)}</code>
              </button>
            ))}
          </nav>
          <div className="run-sidebar-footer">
            <i className="run-status-dot running" /> Running status comes from
            LSF
          </div>
        </aside>
      )}
      {(isSim || recorded) && (
        <div className="mode-banner">
          <FlaskConical size={15} />
          <strong>
            {isSim
              ? "Simulated data"
              : s.hub?.research_live
                ? "Research still running"
                : "Recorded run"}
          </strong>
          <span>
            {isSim
              ? "Local protocol demo. These timings are not evidence of a real GPU improvement."
              : s.hub?.research_live
                ? "Serving results are saved. Independent research continues to update here."
                : `Saved ${s.recorded_mode || "live"} evidence. Controls and live request animation are disabled.`}
          </span>
        </div>
      )}
      <main>
        {s.hub && !s.hub.connected && (
          <div className="error" role="status">
            LSF connection lost. These are cached results; live status, controls
            and request animation are unavailable.
          </div>
        )}
        <div className="heading-row">
          <div>
            <div className="run-id">
              {s.run_id}
              {s.continuous &&
                ` · Round ${s.round || 1} · Continuous optimization`}
            </div>
            <h1>
              {s.phase === "research" && !s.hub?.jobs?.production
                ? "Research, on demand."
                : s.phase === "queued"
                  ? "Waiting for GPUs."
                  : done && s.serving
                    ? "Serving continues."
                    : done
                      ? "Experiment results."
                      : startingServing
                        ? warming
                          ? "Warming the serving engines."
                          : ["calibrating", "aa"].includes(s.phase)
                            ? "Measuring baseline readiness."
                            : "Starting the serving engines."
                        : "Serving, under observation."}
            </h1>
            <p>
              {s.model} <span className="inline-divider" />
              {batchResearch
                ? `A/B: ${servingAllocation}. Research GPU: ${research.gpu?.job_status === "RUN" ? "allocated" : research.gpu?.status === "unallocated" ? "released" : research.gpu?.status || "waiting"}.`
                : "Two serving GPUs. One independent researcher."}
            </p>
          </div>
          <div className="controls">
            <button
              disabled={!canControl}
              onClick={() => control(s.paused ? "resume" : "pause")}
            >
              {s.paused ? <Play size={16} /> : <Pause size={16} />}{" "}
              {s.paused ? "Resume" : "Pause rollout"}
            </button>
            <button
              className="abort"
              disabled={!canControl}
              onClick={() => control("abort")}
            >
              <RotateCcw size={16} />
              Return to baseline
            </button>
          </div>
        </div>
        {error && (
          <div className="error" role="alert">
            <CircleAlert size={17} />
            {error}
            <button onClick={() => setError("")}>Dismiss</button>
          </div>
        )}
        {s.continuous && (
          <section className="loop-status" aria-label="Optimization rounds">
            <div>
              <strong>Round {s.round || 1}</strong>
              <span>
                Baseline {short(s.baseline?.id)} · stage 7 promotes the winner
                and starts the next round
              </span>
            </div>
            <span>Astra continues across rounds</span>
            {!!s.completed_rounds?.length && (
              <details>
                <summary>
                  {s.completed_rounds.length} completed{" "}
                  {s.completed_rounds.length === 1 ? "round" : "rounds"}
                </summary>
                {s.completed_rounds.map((r: Obj) => (
                  <p key={r.round}>
                    Round {r.round}: {short(r.baseline)} → {short(r.deployed)} ·{" "}
                    {n(r.counts?.requests, 0)} requests ·{" "}
                    {n(r.counts?.failures, 0)} failures
                  </p>
                ))}
              </details>
            )}
          </section>
        )}
        <CandidateReview
          key={s.review?.id}
          review={s.review}
          disabled={recorded}
          send={interact}
        />
        <div className="phase-rail" aria-label="Rollout progress">
          {[
            "Baseline",
            "Research",
            "Prepare",
            "Shadow",
            "Canary",
            "Replace",
            "Complete",
          ].map((label, i) => (
            <div
              key={label}
              className={`phase-stop ${i < stage ? "passed" : ""} ${i === stage ? "current" : ""}`}
            >
              <span>{i < stage ? <Check size={12} /> : i + 1}</span>
              {label}
            </div>
          ))}
        </div>
        <div className="view-tabs">
          <button
            className={tab === "overview" ? "selected" : ""}
            onClick={() => setTab("overview")}
          >
            <Layers3 size={15} />
            Experiment
          </button>
          <button
            className={tab === "log" ? "selected" : ""}
            onClick={() => setTab("log")}
          >
            <Terminal size={15} />
            Run log
          </button>
          <div className={`phase-status ${s.phase}`}>
            <span />
            {s.paused ? "Expansion paused" : phaseLabel(s.phase)}
          </div>
        </div>
        {warming && (
          <section className="warmup-panel" aria-label="Phase warm-up">
            <Activity size={23} />
            <div>
              <span className="small-label">Warm-up before measurement</span>
              <h2>
                {warmPurpose}
                {parallelWarmup ? " · A + B in parallel" : ""}
              </h2>
              <p>{warmReason}</p>
              {parallelWarmup && (
                <div
                  className="parallel-warmup"
                  aria-label="Concurrent GPU readiness traffic"
                >
                  {["a", "b"].map((side) => (
                    <span key={side}>
                      <strong>GPU {side.toUpperCase()}</strong>
                      {pairedWarmup
                        ? `${n(s.warmup.requests, 0)} matched warm-up requests`
                        : `${n(s.readiness_traffic[side].completed, 0)} completed · ${n(s.readiness_traffic[side].errors, 0)} errors`}
                    </span>
                  ))}
                </div>
              )}
            </div>
            <div className="warmup-countdown">
              <strong>
                {n(Math.max(0, s.warmup.seconds - warmElapsed), 0)}
                <small> seconds remaining</small>
              </strong>
              <progress
                aria-label="Warm-up progress"
                max={s.warmup.seconds}
                value={warmElapsed}
              />
              <span>
                {pairedWarmup
                  ? `${s.warmup.requests} matched pairs · excluded from evaluation`
                  : parallelWarmup
                    ? "Concurrent phase · readiness totals shown per GPU"
                    : `${s.warmup.requests} warm-up requests · excluded from evaluation`}
              </span>
            </div>
          </section>
        )}
        {investigation?.initial?.decision === "investigate" && (
          <section
            className={`investigation-panel ${investigation.status}`}
            aria-label="Baseline investigation"
          >
            <div className="panel-title">
              <div>
                <span className="small-label">Baseline investigation</span>
                <h2>
                  {investigation.status === "recovered"
                    ? "Baseline consistency recovered"
                    : investigation.status === "held"
                      ? "Serving continues. Promotion is on hold."
                      : investigation.status === "unresolved"
                        ? "Investigation saved for review"
                        : "Giving the baseline more time"}
                </h2>
                <p>{investigation.cause}</p>
              </div>
              <span className="subtle-tag">
                {investigation.status === "recovered"
                  ? "Confirmation passed"
                  : "0% candidate exposure"}
              </span>
            </div>
            <div className="investigation-evidence">
              <div>
                <span>Initial p95 difference</span>
                <strong>
                  {n(Math.abs(investigation.initial.metrics.gain) * 100)}%
                </strong>
                <small>
                  A {n(investigation.initial.metrics.a.p95_tpot_ms)} ms · B{" "}
                  {n(investigation.initial.metrics.b.p95_tpot_ms)} ms
                </small>
              </div>
              <div>
                <span>Initial median TPOT</span>
                <strong>
                  {n(investigation.initial.metrics.a.p50_tpot_ms)} /{" "}
                  {n(investigation.initial.metrics.b.p50_tpot_ms)} ms
                </strong>
                <small>GPU A / GPU B</small>
              </div>
              <div>
                <span>Fresh confirmation</span>
                <strong>
                  {investigation.confirmation
                    ? `${n(Math.abs(investigation.confirmation.metrics.gain) * 100)}% difference`
                    : `${investigation.protocol.confirmation_pairs} pairs`}
                </strong>
                <small>
                  At least {n(investigation.protocol.confirmation_seconds / 60)}{" "}
                  min · both halves checked
                </small>
              </div>
            </div>
            {investigation.confirmation && (
              <p className="investigation-reason">
                {investigation.confirmation.reasons.join(" · ")}
              </p>
            )}
            {investigation.diagnostics && (
              <details>
                <summary>
                  GPU clocks, power, queue and cache diagnostics
                </summary>
                <div className="diagnostic-grid">
                  {["a", "b"].map((side) => {
                    const gpu = investigation.diagnostics.gpus[side] || {};
                    return (
                      <div key={side}>
                        <strong>GPU {side.toUpperCase()}</strong>
                        <span>
                          SM clock {gpu.sm_clock_mhz || "—"} MHz ·{" "}
                          {gpu.pstate || "—"}
                        </span>
                        <span>
                          Power {gpu.power_w || "—"} W · {n(gpu.temperature, 0)}{" "}
                          °C
                        </span>
                        <span>
                          Running{" "}
                          {n(gpu.engine_metrics?.num_requests_running, 0)} ·
                          waiting{" "}
                          {n(gpu.engine_metrics?.num_requests_waiting, 0)}
                        </span>
                        <span>
                          KV cache{" "}
                          {n(gpu.engine_metrics?.kv_cache_usage_perc * 100)}%
                        </span>
                        {gpu.diagnostic_error && (
                          <small>{gpu.diagnostic_error}</small>
                        )}
                      </div>
                    );
                  })}
                </div>
                <p>
                  Host load:{" "}
                  {investigation.diagnostics.host_load
                    .map((v: number) => n(v))
                    .join(" / ")}{" "}
                  · captured{" "}
                  {new Date(
                    investigation.diagnostics.time * 1000,
                  ).toLocaleTimeString()}
                  . Diagnostics support investigation; they do not establish a
                  cause.
                </p>
              </details>
            )}
            {investigation.status === "held" && (
              <p className="investigation-reason">
                Baseline traffic and independent research continue. This run
                holds until{" "}
                {new Date(investigation.hold_until * 1000).toLocaleTimeString()}
                , then saves its evidence and releases the serving GPUs. There
                is no automatic retry until a favorable result appears.
              </p>
            )}
          </section>
        )}
        {done && (
          <section className="run-outcomes" aria-label="Run outcomes">
            <article>
              <span className="small-label">Production rollout</span>
              <h2>{phaseLabel(s.phase)}</h2>
              <p>{s.phase_detail}</p>
              <strong>
                {n(s.counts.candidate_selected, 0)} candidate responses served
              </strong>
            </article>
            <article>
              <span className="small-label">
                Independent research · {research.status?.replaceAll("_", " ")}
              </span>
              <h2>
                {frozenTrial?.e2e_tps_gain != null
                  ? `${n(1 + frozenTrial.e2e_tps_gain, 2)}× E2E token speed`
                  : "Research results"}
              </h2>
              <p>
                {frozenTrial?.e2e_tps_gain != null
                  ? `First frozen candidate: ${n(frozenTrial.baseline_metrics.e2e_tps)} → ${n(frozenTrial.metrics.e2e_tps)} tokens/s. Fresh confirmation: ${n(1 + frozenTrial.confirmation_e2e_tps_gain, 2)}×. ${s.phase === "complete" ? "Production validation passed." : "Production validation is still required."}`
                  : research.direction}
              </p>
              <strong>
                {publishedNotes.length} breakthrough notes published
              </strong>
            </article>
          </section>
        )}
        {tab === "log" ? (
          <section className="event-panel">
            <div className="panel-title">
              <h2>What happened, and why</h2>
              <span>Newest first</span>
            </div>
            {(events.length
              ? events
              : s.recent_events?.slice().reverse() || []
            ).map((e: Obj) => (
              <div className="event-row" key={e.id}>
                <time>{new Date(e.time * 1000).toLocaleTimeString()}</time>
                <span className="event-kind">
                  {e.type.replaceAll("_", " ")}
                </span>
                <span>
                  {e.detail ||
                    e.direction ||
                    e.reason ||
                    e.action ||
                    e.request_id ||
                    e.gpu ||
                    ""}
                </span>
              </div>
            ))}
          </section>
        ) : (
          <>
            <div className="workspace">
              <section className="routing-panel">
                <div className="panel-title">
                  <div>
                    <h2>
                      {recorded
                        ? "Recorded request routing"
                        : s.phase === "queued"
                          ? "Waiting for serving GPUs"
                          : startingServing
                            ? warming
                              ? "Engine warm-up traffic"
                              : ["calibrating", "aa"].includes(s.phase)
                                ? "Baseline measurement traffic"
                                : "Preparing request routing"
                            : "Live request routing"}
                    </h2>
                    <p>
                      {startingServing
                        ? warming
                          ? "Warm-up requests are running directly on the GPUs. Gateway routing starts after readiness and capacity checks; warm-up is excluded from evaluation."
                          : ["calibrating", "aa"].includes(s.phase)
                            ? s.phase_detail
                            : "Starting vLLM on A and B. No requests have been routed yet; each engine must load and warm up first."
                        : s.phase_detail}
                    </p>
                  </div>
                  <span className="subtle-tag">
                    <Activity size={13} />
                    {startingServing
                      ? `${n(
                          Object.values(s.readiness_traffic || {}).reduce(
                            (sum: number, g: any) => sum + g.completed,
                            0,
                          ),
                          0,
                        )} readiness requests`
                      : `${n(s.live_rps, 2)} req/s`}
                  </span>
                </div>
                <div className="route-canvas">
                  <svg
                    viewBox="0 0 910 380"
                    role="img"
                    aria-label={
                      startingServing
                        ? "Readiness requests flow from the warm-up runner to GPU A and GPU B; these requests are excluded from rollout metrics"
                        : "Requests flow through the gateway to production GPU A and GPU B; the selected response is returned to the user"
                    }
                  >
                    <defs>
                      <pattern
                        id="grid"
                        width="18"
                        height="18"
                        patternUnits="userSpaceOnUse"
                      >
                        <circle cx="1" cy="1" r=".65" fill="#d5e0eb" />
                      </pattern>
                    </defs>
                    <rect width="910" height="380" fill="url(#grid)" />
                    <path
                      className="route route-a"
                      d="M 107 187 L 312 187 Q 340 187 365 146 L 410 80 Q 428 64 454 64 L 640 64"
                    />
                    <path
                      className="route route-b"
                      d="M 107 187 L 312 187 Q 340 187 365 229 L 410 303 Q 428 319 454 319 L 640 319"
                    />
                    <path
                      className="return-route"
                      d="M 640 90 L 465 90 Q 440 90 417 120 L 365 186 Q 340 216 310 216 L 110 216"
                    />
                    <path
                      className="return-route candidate-return"
                      d="M 640 345 L 465 345 Q 430 345 405 316 L 365 239 Q 345 216 310 216"
                    />
                    {particles.map((p) => (
                      <RequestParticle key={p.id} particle={p} />
                    ))}
                    <g transform="translate(26 145)">
                      <rect
                        width="92"
                        height="91"
                        rx="17"
                        fill="white"
                        stroke="#c9d7e5"
                      />
                      <circle
                        cx="46"
                        cy="28"
                        r="8"
                        fill="none"
                        stroke="#607b96"
                        strokeWidth="2"
                      />
                      <path
                        d="M30 48 C30 33 62 33 62 48"
                        fill="none"
                        stroke="#607b96"
                        strokeWidth="2"
                      />
                      <text
                        x="46"
                        y="72"
                        textAnchor="middle"
                        className="svg-label"
                      >
                        Users
                      </text>
                    </g>
                    <g transform="translate(207 146)">
                      <rect width="112" height="90" rx="17" fill="#20344a" />
                      <path
                        d="M45 27 H69 M45 34 H69 M45 41 H69"
                        stroke="#b9d0e8"
                        strokeWidth="2"
                      />
                      <text
                        x="56"
                        y="64"
                        textAnchor="middle"
                        fill="white"
                        fontSize="13"
                      >
                        {startingServing ? "Warm-up" : "Gateway"}
                      </text>
                    </g>
                    <text x="375" y="194" className="svg-note">
                      {startingServing
                        ? "Readiness traffic"
                        : "Stable user cohorts"}
                    </text>
                    <text x="375" y="213" className="svg-value">
                      {startingServing
                        ? "Excluded from rollout metrics"
                        : `${s.exposure}% candidate exposure`}
                    </text>
                    {["a", "b"].map((side, i) => {
                      const g = s.gpus[side] || {};
                      return (
                        <g
                          key={side}
                          transform={`translate(640 ${i ? 275 : 20})`}
                        >
                          <rect
                            width="237"
                            height="84"
                            rx="12"
                            fill="white"
                            stroke={side === "a" ? "#a7c4ea" : "#9bcdcf"}
                          />
                          <rect
                            x="0"
                            y="14"
                            width="4"
                            height="56"
                            rx="2"
                            fill={side === "a" ? "#2864c5" : "#087f8c"}
                          />
                          <rect
                            x="16"
                            y="16"
                            width="32"
                            height="32"
                            rx="6"
                            fill={side === "a" ? "#eaf1fc" : "#e6f3f3"}
                          />
                          <path
                            d="M24 24 H40 V40 H24Z M21 27 H24 M40 27 H43 M21 36 H24 M40 36 H43"
                            fill="none"
                            stroke={side === "a" ? "#2864c5" : "#087f8c"}
                            strokeWidth="1.5"
                          />
                          <text x="59" y="30" className="svg-gpu">
                            GPU {side.toUpperCase()}
                            <tspan dx="12" className="svg-note">
                              {s.hardware?.label ||
                                research.hardware?.label ||
                                "A100 40GB"}
                            </tspan>
                          </text>
                          <text x="59" y="49" className="svg-release">
                            {g.release?.id
                              ? short(g.release.id)
                              : g.target_release?.id
                                ? `Starting ${short(g.target_release.id)}`
                                : g.status === "queued"
                                  ? "Awaiting allocation"
                                  : short()}
                          </text>
                          <circle
                            cx="22"
                            cy="67"
                            r="3"
                            fill={g.status === "ready" ? "#087f8c" : "#ae7d35"}
                          />
                          <text x="31" y="71" className="svg-note">
                            {g.status === "unallocated"
                              ? "Not requested"
                              : g.status || "Waiting"}
                          </text>
                          <text
                            x="220"
                            y="71"
                            textAnchor="end"
                            className="svg-note"
                          >
                            {g.utilization == null
                              ? ""
                              : `${n(g.utilization, 0)}% utilization`}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                </div>
                <div className="route-footer">
                  <div className="legend">
                    <span>
                      <i className="legend-line primary-line" />
                      {startingServing
                        ? "Readiness request / response"
                        : "Selected response"}
                    </span>
                    {!startingServing && (
                      <span>
                        <i className="legend-line shadow-line" />
                        Shadow copy
                      </span>
                    )}
                  </div>
                  <span>Sampled request events · exact counters below</span>
                </div>
              </section>
              <aside className="research-panel">
                <div className="research-heading">
                  <span className="research-icon">
                    <FlaskConical size={19} />
                  </span>
                  <div>
                    <h2>
                      {isSim
                        ? "Simulated researcher"
                        : research.backend === "claude-code"
                          ? "Claude Code researcher"
                          : "Astra researcher"}
                    </h2>
                    <span>
                      {isSim
                        ? "Adaptive fixture for local testing"
                        : research.backend === "claude-code"
                          ? `Claude Code · ${research.model}`
                          : `Codex · ${research.model || "gpt-6-astra"}`}
                    </span>
                  </div>
                  <span className="gpu-limit">≤1 GPU</span>
                </div>
                <div
                  className="research-tabs"
                  role="tablist"
                  aria-label="Research view"
                >
                  <button
                    role="tab"
                    aria-selected={researchTab === "research"}
                    onClick={() => setResearchTab("research")}
                  >
                    Research
                  </button>
                  <button
                    role="tab"
                    aria-selected={researchTab === "chat"}
                    onClick={() => setResearchTab("chat")}
                  >
                    Chat
                    {(s.conversation || []).filter(
                      (m: Obj) => m.status === "queued",
                    ).length
                      ? " · queued"
                      : ""}
                  </button>
                </div>
                <div
                  className={`research-content ${researchTab === "chat" ? "chat-content" : ""}`}
                >
                  {researchTab === "chat" ? (
                    <ResearchChat
                      messages={s.conversation || []}
                      disabled={recorded || s.mode === "simulated"}
                      send={interact}
                    />
                  ) : (
                    <>
                      <div className="research-status">
                        <span
                          className={`status-light ${research.status === "failed" ? "bad" : ""}`}
                        />
                        {research.status?.replaceAll("_", " ") || "Waiting"}
                      </div>
                      <h3>
                        {research.direction ||
                          "Waiting for a research direction"}
                      </h3>
                      <p>
                        {research.hypothesis ||
                          "The research agent will report its hypothesis here before each investigation."}
                      </p>
                      {research.status === "warming" && research.warmup && (
                        <div className="research-warmup">
                          <strong>Warm-up · {research.warmup.target}</strong>
                          <span>
                            {n(
                              Math.max(
                                0,
                                research.warmup.seconds -
                                  (recorded
                                    ? research.warmup.elapsed
                                    : now / 1000 - research.warmup.started_at),
                              ),
                              0,
                            )}{" "}
                            seconds remaining
                          </span>
                          <p>Performance measurement starts afterward.</p>
                        </div>
                      )}
                      {research.status === "measuring" &&
                        research.trial_started_at && (
                          <div className="elapsed">
                            <Activity size={13} />
                            {n(
                              Math.max(
                                0,
                                now / 1000 - research.trial_started_at,
                              ),
                              0,
                            )}
                            s in current trial
                          </div>
                        )}
                      <div className="research-resource">
                        <Cpu size={16} />
                        <div>
                          <strong>
                            {research.gpu?.job_status === "RUN" &&
                            research.gpu?.job_id
                              ? "Research GPU allocated"
                              : research.compute === "cpu"
                                ? "CPU agent · GPU on demand"
                                : "Development GPU"}
                          </strong>
                          <span>
                            {research.gpu?.status === "unallocated"
                              ? "No GPU allocated"
                              : research.gpu?.job_id
                                ? `${research.hardware?.label || research.gpu?.name || "GPU"} · job ${research.gpu.job_id} · ${research.gpu.job_status}`
                                : research.gpu?.name ||
                                  "Waiting for allocation"}
                          </span>
                        </div>
                        <span>
                          {research.gpu?.status === "loading"
                            ? "Loading model"
                            : research.gpu?.status || "Offline"}
                        </span>
                      </div>
                      <div className="trial-title">
                        <h4>Research trail</h4>
                        <span>{research.trials?.length || 0} measurements</span>
                      </div>
                      <div className="trials">
                        {research.trials?.length ? (
                          research.trials
                            .slice()
                            .reverse()
                            .map((trial: Obj, i: number) => (
                              <div
                                className="trial"
                                key={`${trial.index}-${i}`}
                              >
                                <div
                                  className={`trial-dot ${["candidate frozen", "promising"].includes(trial.decision) ? "accepted" : trial.decision === "failed" ? "failed" : ""}`}
                                >
                                  {trial.decision === "candidate frozen" ? (
                                    <LockKeyhole size={10} />
                                  ) : (
                                    trial.index
                                  )}
                                </div>
                                <div>
                                  <strong>{trial.direction}</strong>
                                  <span>
                                    {trial.decision}
                                    {trial.gain != null && trial.index > 0
                                      ? ` · ${n(trial.gain * 100)}% TPOT improvement`
                                      : ""}
                                  </span>
                                  {trial.reason && <p>{trial.reason}</p>}
                                  {trial.e2e_tps_gain != null && (
                                    <p>
                                      <b>{n(1 + trial.e2e_tps_gain, 2)}× E2E</b>{" "}
                                      · {n(trial.baseline_metrics?.e2e_tps)} →{" "}
                                      {n(trial.metrics?.e2e_tps)} tokens/s
                                      {trial.confirmation_e2e_tps_gain !=
                                        null &&
                                        ` · confirmation ${n(1 + trial.confirmation_e2e_tps_gain, 2)}×`}
                                    </p>
                                  )}
                                </div>
                              </div>
                            ))
                        ) : (
                          <div className="empty-state">
                            Experiments will appear here as the researcher tests
                            ideas.
                          </div>
                        )}
                      </div>
                      {research.notes?.length > 0 && (
                        <div className="breakthrough-notes">
                          <h4>Breakthrough notes</h4>
                          {research.notes.map((note: Obj) => (
                            <p key={note.id}>
                              {note.status === "published" ? (
                                <a
                                  href={note.url}
                                  target="_blank"
                                  rel="noreferrer"
                                >
                                  {note.trial
                                    ? `Trial ${note.trial} breakthrough`
                                    : "Published breakthrough"}{" "}
                                  <ArrowRight size={12} />
                                </a>
                              ) : (
                                <span>
                                  Publication pending · evidence saved
                                </span>
                              )}
                            </p>
                          ))}
                        </div>
                      )}
                      {research.messages?.length > 0 && (
                        <details className="agent-message">
                          <summary>
                            Latest agent update <ChevronDown size={14} />
                          </summary>
                          <p>{research.messages.at(-1).text}</p>
                        </details>
                      )}
                    </>
                  )}
                </div>
                <div className="frozen-candidate">
                  <LockKeyhole size={16} />
                  <div>
                    <strong>
                      {s.candidate ? "Candidate frozen" : "No candidate yet"}
                    </strong>
                    <p>
                      {s.candidate ? (
                        <>
                          <code>{short(s.candidate.release.id)}</code>{" "}
                          {done && s.phase !== "complete"
                            ? "is preserved for production validation."
                            : "stays unchanged while research continues."}
                        </>
                      ) : (
                        "Only independently measured results can enter shadow validation."
                      )}
                    </p>
                  </div>
                </div>
              </aside>
              <div className="gpu-panels">
                {["a", "b"].map((side) => (
                  <GPUCard
                    key={side}
                    side={side}
                    gpu={s.gpus[side] || {}}
                    baseline={s.baseline}
                  />
                ))}
              </div>
              <CodingTraffic
                benchmark={s.benchmark || {}}
                traces={s.traces || []}
                simulated={isSim}
                recorded={recorded}
              />
              <section className="evidence-panel">
                <div className="panel-title">
                  <div>
                    <h2>
                      {aaWindow
                        ? "Baseline consistency"
                        : "Evidence before expansion"}
                    </h2>
                    <p>
                      {s.metrics_window?.kind === "warmup"
                        ? "Warm-up traffic is excluded. Measurement starts afterward."
                        : s.metrics_window
                          ? `Paired window: ${phaseLabel(s.metrics_window.phase)} · A ${short(s.metrics_window.releases?.a)} / B ${short(s.metrics_window.releases?.b)}`
                          : "Concurrent, matched requests. Warm-up is excluded."}
                    </p>
                  </div>
                  <span className="subtle-tag">
                    {m?.paired || 0} valid pairs
                  </span>
                </div>
                <div className="metric-grid">
                  <Metric
                    title="Time per output token"
                    unit="ms / token"
                    a={m?.a?.p95_tpot_ms}
                    b={m?.b?.p95_tpot_ms}
                    note="p95 · lower is better"
                  />
                  <Metric
                    title="Time to first token"
                    unit="ms"
                    a={m?.a?.p95_ttft_ms}
                    b={m?.b?.p95_ttft_ms}
                    note="p95 · user experience guard"
                  />
                  <Metric
                    title="End-to-end token speed"
                    unit="tokens / s"
                    a={m?.a?.e2e_tps}
                    b={m?.b?.e2e_tps}
                    note="Includes queueing and prefill"
                  />
                  <Metric
                    title="Live output rate"
                    unit="tokens / s"
                    a={m?.a?.output_tps}
                    b={m?.b?.output_tps}
                    note="Delivered rate, not peak capacity"
                  />
                </div>
                <div className="evidence-bottom">
                  <div>
                    <span className="small-label">
                      {aaWindow
                        ? "Baseline GPU difference"
                        : "Measured TPOT change"}
                    </span>
                    <strong
                      className={
                        !aaWindow && gain != null && gain > 0 ? "good-text" : ""
                      }
                    >
                      {gain == null
                        ? "Collecting evidence"
                        : `${n(Math.abs(gain) * 100)}% ${aaWindow ? "difference" : gain >= 0 ? "faster" : "slower"}`}
                    </strong>
                  </div>
                  <p>
                    {aaWindow
                      ? "Both cards ran the same baseline. This consistency check must pass before candidate evaluation."
                      : m?.gain_lower != null
                        ? `Adjusted interval: ${n(m.gain_lower * 100)}% to ${n(m.gain_upper * 100)}% improvement.`
                        : "An uncertainty interval appears at the scheduled evaluation checkpoint."}
                  </p>
                </div>
              </section>
            </div>
            <section className={`gate-panel ${gate?.decision || ""}`}>
              <div className="gate-icon">
                {gate?.decision === "expand" ? (
                  <Check size={22} />
                ) : gate?.decision === "abort" ? (
                  <CircleAlert size={22} />
                ) : (
                  <Activity size={22} />
                )}
              </div>
              <div className="gate-copy">
                <h2>
                  {done
                    ? phaseLabel(s.phase)
                    : warming
                      ? "Warming up before measurement"
                      : gate?.decision === "expand"
                        ? "This checkpoint passed"
                        : gate?.decision === "abort"
                          ? "Expansion stopped"
                          : done
                            ? phaseLabel(s.phase)
                            : "The next step is earned by evidence"}
                </h2>
                <p>{gate?.reasons?.join(" · ") || s.phase_detail}</p>
              </div>
              <div className="gate-progress">
                <div>
                  <span>{warming ? "Warm-up seconds" : "Paired requests"}</span>
                  <strong>
                    {warming
                      ? n(warmElapsed, 0)
                      : (gate?.pairs ?? m?.paired ?? 0)}
                    {warming
                      ? ` / ${s.warmup.seconds}`
                      : gate?.required_pairs
                        ? ` / ${gate.required_pairs}`
                        : ""}
                  </strong>
                </div>
                {(warming || gate?.required_pairs) && (
                  <progress
                    max={
                      warming ? s.warmup.seconds : gate?.required_pairs || 128
                    }
                    value={
                      warming ? warmElapsed : (gate?.pairs ?? m?.paired ?? 0)
                    }
                  />
                )}
              </div>
              <div className="headroom">
                <span>Validated single-card rate</span>
                <strong>
                  {n(s.validated_rps, 2)} <small>req/s</small>
                </strong>
                <span>Live load capped at half</span>
              </div>
            </section>
            <div className="bottom-stats">
              <span>
                <strong>{n(s.counts.requests, 0)}</strong> requests observed
              </span>
              <span>
                <strong>{n(s.counts.candidate_selected, 0)}</strong> candidate
                responses selected
              </span>
              <span>
                <strong>{n(s.counts.failures, 0)}</strong> failed request groups
              </span>
              <span>
                Runtime <code>{s.versions?.vllm || "—"}</code>
              </span>
            </div>
          </>
        )}
        <footer>
          <span>
            Canary lab <span className="inline-divider" /> Research can explore.
            Measurements decide.
          </span>
          <span>
            {s.host || "Local"}{" "}
            {isSim && !done && s.phase.startsWith("canary") && (
              <button className="text-button" onClick={() => control("fault")}>
                Test simulated rollback
              </button>
            )}
          </span>
        </footer>
      </main>
    </div>
  );
}

function GPUCard({
  side,
  gpu,
  baseline,
}: {
  side: string;
  gpu: Obj;
  baseline: Obj;
}) {
  const release = gpu.release || gpu.target_release;
  const loading = !gpu.release && gpu.status === "loading";
  const cfg = release?.config || {};
  const isBase = release?.id === baseline?.id;
  return (
    <section className={`gpu-card gpu-${side}`}>
      <div className="gpu-card-title">
        <Cpu size={17} />
        <h3>Production {side.toUpperCase()}</h3>
        <span>
          {loading
            ? "Starting vLLM"
            : gpu.status === "warming"
              ? "Warming up"
              : gpu.release
                ? isBase
                  ? "Baseline"
                  : "Candidate"
                : gpu.status === "loading"
                  ? "Loading"
                  : gpu.status === "queued"
                    ? "Queued"
                    : gpu.status === "unallocated"
                      ? "Not requested"
                      : "Offline"}
        </span>
      </div>
      <div className="release-line">
        <GitCommitHorizontal size={16} />
        <code>
          {release?.id
            ? short(release.id)
            : gpu.status === "queued"
              ? "Awaiting allocation"
              : short()}
        </code>
        <span>
          {loading
            ? "Configuration being loaded"
            : release?.bundle_sha256
              ? "Code bundle"
              : release
                ? "Serving configuration"
                : "No version loaded"}
        </span>
      </div>
      {loading && (
        <p className="startup-detail" role="status">
          {gpu.startup?.detail ||
            "Starting vLLM; waiting for the engine to become ready."}
          {gpu.startup?.elapsed_seconds != null && (
            <span> · {n(gpu.startup.elapsed_seconds / 60, 1)} min elapsed</span>
          )}
        </p>
      )}
      <div className="config-values">
        {release?.launch_kind === "bundle" ? (
          <p>
            {cfg.change ||
              "Custom serving code from the frozen Astra candidate"}
          </p>
        ) : (
          <>
            <span>
              Execution{" "}
              <strong>
                {release ? (cfg.eager ? "Eager" : "CUDA graphs") : "—"}
              </strong>
            </span>
            <span>
              Sequences <strong>{cfg.max_num_seqs ?? "—"}</strong>
            </span>
            <span>
              Token budget <strong>{cfg.max_num_batched_tokens ?? "—"}</strong>
            </span>
            <span>
              Prefix cache{" "}
              <strong>
                {release ? (cfg.prefix_cache ? "On" : "Off") : "—"}
              </strong>
            </span>
          </>
        )}
      </div>
      <div className="memory">
        <span>GPU memory</span>
        <span>
          {n(gpu.memory_used_mb / 1024)} / {n(gpu.memory_total_mb / 1024, 0)} GB
        </span>
        <div>
          <i
            style={{
              width: `${Math.min(100, ((gpu.memory_used_mb || 0) / (gpu.memory_total_mb || 40960)) * 100)}%`,
            }}
          />
        </div>
      </div>
      <details className="version-details">
        <summary>
          Version details <ChevronDown size={12} />
        </summary>
        <dl>
          <dt>Application commit</dt>
          <dd>{release?.source_commit || "—"}</dd>
          <dt>vLLM</dt>
          <dd>{release?.runtime?.vllm || "—"}</dd>
          <dt>Source bundle</dt>
          <dd>{release?.bundle_sha256 || "Stock vLLM"}</dd>
          <dt>Physical GPU</dt>
          <dd>{gpu.uuid || "Not allocated"}</dd>
        </dl>
      </details>
    </section>
  );
}

function Metric({
  title,
  unit,
  a,
  b,
  note,
}: {
  title: string;
  unit: string;
  a?: number;
  b?: number;
  note: string;
}) {
  const max = Math.max(a || 0, b || 0, 1);
  return (
    <div className="metric">
      <h3>{title}</h3>
      <div className="metric-values">
        <span className="a-color">
          {n(a)}
          <small>A</small>
        </span>
        <span className="metric-divider">/</span>
        <span className="b-color">
          {n(b)}
          <small>B</small>
        </span>
      </div>
      <div className="metric-unit">{unit}</div>
      <div className="metric-bars">
        <i style={{ width: `${((a || 0) / max) * 100}%` }} />
        <i style={{ width: `${((b || 0) / max) * 100}%` }} />
      </div>
      <p>{note}</p>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
