"use client";

// One question and its answer. A question saved from the test run opens at once and costs nothing; any other
// question streams from the API. States: searching → writing → answered, refused, stopped or failed.

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import AskBox from "../ask-box";
import { findRecorded, GATE, RUN_DATE, SUGGESTIONS, TOPICS, type Source } from "../data";
import { ChatError, sendFeedback, streamChat, type ChatEvent } from "../stream";

const REFUSAL = "I can't find this in my sources.";

type Phase = "searching" | "writing" | "done" | "stopped" | "error";
type State = {
  phase: Phase;
  answer: string;
  sources: Source[];
  gated: boolean;
  threshold: number;
  recorded: boolean;
  searchedAs?: string;
  error?: string;
};

const fresh = (): State => ({ phase: "searching", answer: "", sources: [], gated: false, threshold: GATE, recorded: false });

function initial(q: string): State {
  const rec = findRecorded(q);
  if (!rec) return fresh();
  return {
    phase: "done",
    answer: rec.answer,
    sources: rec.sources,
    gated: rec.gated,
    threshold: GATE,
    recorded: true,
    searchedAs: rec.searchedAs,
  };
}

function reduce(s: State, ev: ChatEvent): State {
  switch (ev.type) {
    case "sources":
      return {
        ...s,
        phase: "writing",
        sources: ev.sources,
        gated: ev.gated,
        threshold: ev.threshold ?? GATE,
        searchedAs: ev.searched_as ?? undefined,
      };
    case "token":
      return { ...s, answer: s.answer + ev.text };
    case "error":
      return { ...s, phase: "error", error: ev.message };
    default:
      return s;
  }
}

const best = (sources: Source[]) => Math.max(0, ...sources.map((x) => x.score ?? 0));
const isRefusal = (s: State) => s.phase === "done" && (s.gated || s.answer.trim().startsWith(REFUSAL));

export default function Answer() {
  const q = (useSearchParams().get("q") ?? "").trim();
  // a new question remounts the view, so no state carries over from the last one
  return <AnswerView key={q} q={q} />;
}

function AnswerView({ q }: { q: string }) {
  const [s, setS] = useState<State>(() => initial(q));
  const [attempt, setAttempt] = useState(0);
  const ctrl = useRef<AbortController | null>(null);
  const userStopped = useRef(false);
  const live = !!q && !s.recorded;

  useEffect(() => {
    if (!live) return;
    const c = new AbortController();
    ctrl.current = c;
    userStopped.current = false;
    streamChat(q, (ev) => setS((x) => reduce(x, ev)), c.signal)
      .then(() => setS((x) => (x.phase === "error" ? x : { ...x, phase: "done" })))
      .catch((e: Error) => {
        if (e.name === "AbortError") {
          if (userStopped.current) setS((x) => ({ ...x, phase: "stopped" }));
          return;
        }
        const error = e instanceof ChatError ? e.message : "Something went wrong. Please try again.";
        setS((x) => ({ ...x, phase: "error", error }));
      });
    return () => c.abort();
  }, [q, live, attempt]);

  const stop = () => {
    userStopped.current = true;
    ctrl.current?.abort();
  };
  const retry = () => {
    setS(fresh());
    setAttempt((a) => a + 1);
  };

  const busy = s.phase === "searching" || s.phase === "writing";
  const refused = isRefusal(s);
  const top = best(s.sources);
  const announce =
    s.phase === "searching"
      ? "Searching the sources."
      : s.phase === "done"
        ? refused
          ? "Not in my sources."
          : "Answer ready."
        : s.phase === "stopped"
          ? "Stopped."
          : s.phase === "error"
            ? s.error
            : "";

  return (
    <>
      <main className="answer-main">
        <div className="wrap">
          <div className="read">
            <Link href="/" className="back">
              <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
                <path d="M10 3.5L5.5 8l4.5 4.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              New question
            </Link>
            <p className="sr-only" role="status" aria-live="polite">
              {announce}
            </p>

            {!q ? (
              <>
                <h1 className="q-title">Ask a health question</h1>
                <p className="box__text">Type a question about the heart, blood, diabetes or metabolism in the box below.</p>
              </>
            ) : (
              <>
                <h1 className="q-title">{q}</h1>
                <Status s={s} refused={refused} top={top} busy={busy} onStop={stop} />
                {s.searchedAs && (
                  <p className="searched-as">
                    Searched in medical terms: <q>{s.searchedAs}</q>
                  </p>
                )}

                {s.phase === "error" && (
                  <div className="box box--bad">
                    <p className="box__title">{s.error}</p>
                    <div className="feedback">
                      <button type="button" className="pill-btn" onClick={retry}>
                        Try again
                      </button>
                    </div>
                  </div>
                )}

                {refused ? (
                  <Refusal s={s} top={top} />
                ) : (
                  <>
                    {s.answer && (
                      <div className="answer">
                        <AnswerText text={s.answer} sources={s.sources} />
                      </div>
                    )}
                    {s.phase === "done" && !s.recorded && <Feedback q={q} s={s} />}
                    {s.sources.length > 0 && <SourceList s={s} />}
                  </>
                )}
              </>
            )}
          </div>
        </div>
      </main>

      <div className="dock">
        <div className="wrap">
          <div className="read">
            <AskBox id="q2" label="Ask another question" placeholder="Ask another question" autoFocus={!q} />
            <p className="note">For learning only, not medical advice. Please don&apos;t type personal details.</p>
          </div>
        </div>
      </div>
    </>
  );
}

function Status({ s, refused, top, busy, onStop }: { s: State; refused: boolean; top: number; busy: boolean; onStop: () => void }) {
  const match = s.sources.length > 0 && top > 0 && (
    <span>
      Best match {top.toFixed(2)} · needs {s.threshold.toFixed(2)} to answer
    </span>
  );
  return (
    <div className="status">
      {s.phase === "searching" && <span className="badge">Searching {TOPICS} topics…</span>}
      {s.phase === "writing" && <span className="badge">Writing the answer…</span>}
      {s.phase === "stopped" && <span className="badge">Stopped</span>}
      {s.phase === "error" && <span className="badge badge--bad">Didn&apos;t finish</span>}
      {s.phase === "done" &&
        (refused ? (
          <span className="badge badge--warn">
            <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true">
              <circle cx="8" cy="8" r="6" fill="none" stroke="currentColor" strokeWidth="1.6" />
              <path d="M8 5v3.5M8 10.8v.2" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
            </svg>
            Not in my sources
          </span>
        ) : (
          <span className="badge badge--ok">
            <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true">
              <path d="M3.5 8.3l3 3 6-6.3" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            Answered from {s.sources.length} sources
          </span>
        ))}
      {(s.phase === "done" || s.phase === "writing") && match}
      {s.recorded && <span>Saved answer from the test run, {RUN_DATE}</span>}
      {busy && (
        <button type="button" className="text-btn" onClick={onStop}>
          Stop
        </button>
      )}
    </div>
  );
}

/** "text [1] more [1][2]" → text with numbered citation links to the sources below. */
function AnswerText({ text, sources }: { text: string; sources: Source[] }) {
  const parts = text.split(/(\[\d+\])/g);
  return (
    <>
      {parts.map((p, i) => {
        const m = p.match(/^\[(\d+)\]$/);
        if (!m) {
          // "cells. [1]" reads "cells.¹": drop the space before a citation
          const beforeCite = /^\[\d+\]$/.test(parts[i + 1] ?? "");
          return <span key={i}>{beforeCite ? p.replace(/\s+$/, "") : p}</span>;
        }
        const src = sources.find((x) => x.n === Number(m[1]));
        if (!src) return null;
        return (
          <a key={i} className="cite" href={`#src-${src.n}`} title={`${src.title}: ${src.section}`} aria-label={`Source ${src.n}`}>
            {src.n}
          </a>
        );
      })}
    </>
  );
}

const citedIn = (answer: string) => new Set([...answer.matchAll(/\[(\d+)\]/g)].map((m) => Number(m[1])));

function SourceList({ s }: { s: State }) {
  const cited = citedIn(s.answer);
  return (
    <>
      <h2 className="sub-h">Sources</h2>
      <p className="note">
        The {s.sources.length} MedlinePlus sections the answer was allowed to use. Numbers in the answer point here.
      </p>
      <ol className="sources">
        {s.sources.map((x) => {
          const isCited = cited.has(x.n);
          return (
            <li key={x.n} id={`src-${x.n}`}>
              <a className={`source${isCited ? " is-cited" : ""}`} href={x.url} target="_blank" rel="noreferrer">
                <span className="source__n" aria-hidden="true">
                  {x.n}
                </span>
                <span style={{ minWidth: 0 }}>
                  <span className="source__title">{x.title}</span>
                  <span className="source__sec">
                    {x.section ? `${x.section} · ` : ""}medlineplus.gov
                  </span>
                </span>
                <span className="source__score">
                  {isCited ? "Cited" : "Read"}
                  {x.score !== null ? ` · ${x.score.toFixed(2)}` : ""}
                </span>
              </a>
            </li>
          );
        })}
      </ol>
    </>
  );
}

function Refusal({ s, top }: { s: State; top: number }) {
  const under = s.gated || top < s.threshold;
  return (
    <>
      <div className="box box--warn">
        <p className="box__title">{REFUSAL}</p>
        <p className="box__text">
          None of the MedlinePlus sections I can read cover this well enough, so I won&apos;t guess. For questions about
          your own treatment or doses, ask a doctor or pharmacist.
        </p>
      </div>

      {s.sources.length > 0 && (
        <>
          <h2 className="sub-h">{under ? "Closest matches, all under the line" : "Closest matches"}</h2>
          <p className="note">CiteSure answers only when a section scores {s.threshold.toFixed(2)} or more.</p>
          <div className="card matches">
            {s.sources.slice(0, 3).map((x) => (
              <div key={x.n} className="match">
                <span style={{ minWidth: 0 }}>
                  <span className="source__title">{x.title}</span>
                  <span className="source__sec">{x.section}</span>
                </span>
                <span className="match__track" aria-hidden="true">
                  <span className="match__fill" style={{ display: "block", width: `${Math.round((x.score ?? 0) * 100)}%` }} />
                  <span className="match__line" style={{ left: `${s.threshold * 100}%` }} />
                </span>
                <span className="match__val">{x.score !== null ? x.score.toFixed(2) : ""}</span>
              </div>
            ))}
          </div>
          <p className="chart-note" style={{ marginTop: 8 }}>
            The dark line marks {s.threshold.toFixed(2)}.
          </p>
        </>
      )}

      <h2 className="sub-h">Questions it can answer</h2>
      <div className="chips" style={{ marginTop: 12 }}>
        {SUGGESTIONS.map((x) => (
          <Link key={x} className="chip" href={{ pathname: "/ask/", query: { q: x } }}>
            {x}
          </Link>
        ))}
      </div>
    </>
  );
}

function Feedback({ q, s }: { q: string; s: State }) {
  const [rating, setRating] = useState<1 | -1 | null>(null);
  const [msg, setMsg] = useState("");
  const rate = async (r: 1 | -1) => {
    setRating(r);
    try {
      await sendFeedback({ question: q, answer: s.answer, rating: r, source_urls: s.sources.map((x) => x.url) });
      setMsg("Thanks, noted.");
    } catch {
      setRating(null);
      setMsg("Couldn't send that. Please try again.");
    }
  };
  return (
    <div className="feedback">
      <span>Was this helpful?</span>
      <button type="button" className="pill-btn" aria-pressed={rating === 1} disabled={rating !== null} onClick={() => rate(1)}>
        Yes
      </button>
      <button type="button" className="pill-btn" aria-pressed={rating === -1} disabled={rating !== null} onClick={() => rate(-1)}>
        No
      </button>
      {msg && (
        <span role="status" className="note">
          {msg}
        </span>
      )}
    </div>
  );
}
