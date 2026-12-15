import React, { useState } from "react";

import type {
  CandidateReviewData,
  CodingBenchmark,
  GuidanceMessage,
  SealedTrace,
  SendResearchAction,
} from "./researchTypes";
const text = (value: unknown) =>
  typeof value === "string" ? value : JSON.stringify(value, null, 2);

export function CandidateReview({
  review,
  disabled,
  send,
}: {
  review?: CandidateReviewData;
  disabled: boolean;
  send: SendResearchAction;
}) {
  const [reason, setReason] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  if (!review) return null;
  const decide = async (decision: "approved" | "rejected") => {
    setBusy(true);
    setError("");
    try {
      await send("review", { review_id: review.id, decision, reason });
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };
  const pending = review.status === "pending";
  const evidence = review.evidence || {},
    writeup = review.writeup || {};
  // Older simulated reviews retain this boilerplate in their immutable saved writeup.
  const why =
    typeof writeup.why_it_worked === "string"
      ? writeup.why_it_worked.replace(
          " The local fixture models this effect; it is not a measured hardware claim.",
          "",
        )
      : writeup.why_it_worked;
  return (
    <section
      className={`candidate-review ${pending ? "pending" : ""}`}
      aria-label="Candidate deployment review"
    >
      <div className="review-heading">
        <div>
          <h2>
            {pending ? "Your approval is needed" : `Candidate ${review.status}`}
          </h2>
          <p>
            {pending
              ? "Both GPUs keep serving the baseline. Approving allows this exact candidate to begin canary validation."
              : "Decision saved for this candidate."}
          </p>
        </div>
        <span className="subtle-tag">Round {review.round}</span>
      </div>
      <h3>{writeup.title || review.direction || "Proposed serving change"}</h3>
      <div className="review-explanation">
        {[
          ["What changes", writeup.what_changed],
          ["Why it should help", why],
          ["How it works", writeup.how_it_works],
        ].map(([label, value]) => (
          <div key={label as string}>
            <strong>{String(label)}</strong>
            <p>
              {value
                ? text(value)
                : "No explanation supplied. Inspect the code and evidence below."}
            </p>
          </div>
        ))}
      </div>
      <p className="review-versions">
        Baseline <code>{review.baseline}</code> → Candidate{" "}
        <code>{review.release}</code>
      </p>
      <div className="review-metrics">
        <span>
          Measured E2E speed{" "}
          <b>
            {evidence.e2e_tps_gain == null
              ? "—"
              : `${(100 * evidence.e2e_tps_gain).toFixed(1)}% improvement`}
          </b>
        </span>
        <span>
          Independent repeat{" "}
          <b>
            {evidence.repeat_e2e_tps_gain == null
              ? "Not established"
              : `${(100 * evidence.repeat_e2e_tps_gain).toFixed(1)}% improvement`}
          </b>
        </span>
      </div>
      <details>
        <summary>
          Code changes and correctness evidence ({review.changes?.length || 0}{" "}
          files)
        </summary>
        <pre>{JSON.stringify(evidence, null, 2)}</pre>
        {review.changes?.map((change) => (
          <details key={change.path}>
            <summary>
              {change.path}
              {change.truncated ? " · preview truncated" : ""}
            </summary>
            <pre>{change.diff}</pre>
          </details>
        ))}
        {writeup.limitations && <p>{text(writeup.limitations)}</p>}
        <p>{review.limitations}</p>
      </details>
      {pending && (
        <div className="review-actions">
          <label>
            Guidance or rejection reason
            <textarea
              value={reason}
              onChange={(e) => setReason(e.target.value)}
              maxLength={4000}
              placeholder="Optional: tell Astra what to do differently"
            />
          </label>
          <div>
            <button
              className="approve-deployment"
              disabled={disabled || busy}
              onClick={() => decide("approved")}
            >
              Approve for canary deployment
            </button>
            <button
              className="reject-deployment"
              disabled={disabled || busy}
              onClick={() => decide("rejected")}
            >
              Reject and discard idea
            </button>
          </div>
        </div>
      )}
      {error && <p role="alert">{error}</p>}
    </section>
  );
}

export function ResearchChat({
  messages,
  disabled,
  send,
}: {
  messages: GuidanceMessage[];
  disabled: boolean;
  send: SendResearchAction;
}) {
  const [draft, setDraft] = useState(""),
    [busy, setBusy] = useState(false),
    [error, setError] = useState("");
  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!draft.trim()) return;
    setBusy(true);
    setError("");
    try {
      await send("chat", { text: draft });
      setDraft("");
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="research-chat">
      <p>
        Guide the current research direction. Messages reach Astra while it
        works; deployment still requires the review above.
      </p>
      <div
        className="chat-transcript"
        role="log"
        aria-label="Conversation with Astra"
      >
        {!messages.length && (
          <p className="empty-state">
            Ask about a result, suggest an experiment, or explain a constraint.
          </p>
        )}
        {messages.map((m) => (
          <article key={m.id} className={`chat-message ${m.role}`}>
            <div>
              <strong>{m.role === "user" ? "You" : "Astra"}</strong>
              <span>
                {m.status === "turn_finished"
                  ? "Turn finished"
                  : m.status?.replaceAll("_", " ")}
              </span>
            </div>
            <p>{m.text}</p>
            {m.error && <p role="alert">{m.error}</p>}
          </article>
        ))}
      </div>
      <form onSubmit={submit}>
        <label htmlFor="research-guidance">Message Astra</label>
        <textarea
          id="research-guidance"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          maxLength={16000}
          placeholder="Try profiling the long-context tool calls…"
          disabled={disabled || busy}
        />
        <button type="submit" disabled={disabled || busy || !draft.trim()}>
          {busy ? "Sending…" : "Send guidance"}
        </button>
        {disabled && <small>Start a live run to send guidance.</small>}
        {error && <p role="alert">{error}</p>}
      </form>
    </div>
  );
}

export function CodingTraffic({
  benchmark,
  traces,
  simulated = false,
  recorded = false,
}: {
  benchmark: CodingBenchmark;
  traces: SealedTrace[];
  simulated?: boolean;
  recorded?: boolean;
}) {
  if (simulated)
    return (
      <section className="coding-traffic">
        <div>
          <h2>Coding traffic preview</h2>
          <p>
            OpenCode, SWE-bench scoring, and recorded traffic replay are
            available in real LSF runs. This local simulator does not run them.
          </p>
        </div>
      </section>
    );
  if (recorded && !benchmark.dataset)
    return (
      <section className="coding-traffic">
        <div>
          <h2>Coding workload</h2>
          <p>
            This historical run has no OpenCode or SWE-bench records. The new
            workload applies to future experiments.
          </p>
        </div>
      </section>
    );
  return (
    <section
      className="coding-traffic"
      aria-label="Coding benchmark and recorded traffic"
    >
      <div>
        <h2>Real coding workload</h2>
        <p>
          {benchmark.dataset || "SWE-bench Verified"} · OpenCode ·{" "}
          {benchmark.status || "Waiting for workload job"}
        </p>
        <strong>
          {benchmark.solved || 0} solved / {benchmark.evaluated || 0} officially
          evaluated
        </strong>
        <span>
          {" "}
          · {benchmark.failures || 0} infrastructure or agent failures
        </span>
        <p className="muted">
          Official repository tests determine solved status. Replay timing is
          reported separately.
        </p>
        <details>
          <summary>Task progress ({benchmark.tasks?.length || 0})</summary>
          {benchmark.tasks
            ?.slice(-12)
            .reverse()
            .map((t) => (
              <p key={t.attempt}>
                <code>{t.instance_id}</code> — {t.status}
                {t.error && `: ${t.error}`}
              </p>
            ))}
        </details>
      </div>
      <div>
        <h3>Recorded traffic</h3>
        <p>{traces.length} sealed windows available to Astra for replay.</p>
        {traces.slice(0, 3).map((t) => (
          <p key={t.id}>
            <code>{t.id.slice(0, 12)}</code> · {t.requests} requests ·{" "}
            {Math.round(t.duration_seconds)}s
          </p>
        ))}
        <small>
          Original request bodies and arrival timing. Warm-up is excluded from
          performance evidence.
        </small>
      </div>
    </section>
  );
}
