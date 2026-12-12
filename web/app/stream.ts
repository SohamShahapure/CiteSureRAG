// Calls the CiteSure API's /chat endpoint and reads its server-sent events.
// Every line is parsed on its own, so one bad line is skipped instead of ending the answer, and a stream
// that closes without its "done" event is reported as cut off.

import type { Source } from "./data";

export const API = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export type ChatEvent =
  | { type: "sources"; sources: Source[]; gated: boolean; threshold?: number; searched_as?: string | null }
  | { type: "token"; text: string }
  | { type: "error"; message: string }
  | { type: "done"; timing?: { retrieve_s: number; total_s: number } };

export class ChatError extends Error {}

function httpMessage(status: number): string {
  if (status === 429) return "Too many questions in a minute. Wait a moment, then ask again.";
  if (status === 422) return "Questions can be 1 to 500 characters long.";
  if (status === 503) return "Search is unavailable right now. Please try again in a minute.";
  return `The server answered with an error (${status}). Please try again.`;
}

export async function streamChat(question: string, onEvent: (e: ChatEvent) => void, signal: AbortSignal) {
  let res: Response;
  try {
    res = await fetch(`${API}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
      signal,
    });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ChatError("Can't reach CiteSure right now. Please try again in a minute.");
  }
  if (!res.ok || !res.body) throw new ChatError(httpMessage(res.status));

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  let sawDone = false;
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let cut: number;
      while ((cut = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, cut);
        buf = buf.slice(cut + 2);
        for (const line of block.split("\n")) {
          if (!line.startsWith("data: ")) continue;
          let ev: ChatEvent;
          try {
            ev = JSON.parse(line.slice(6));
          } catch {
            continue; // a malformed line: skip it, keep the answer
          }
          if (ev.type === "done") sawDone = true;
          onEvent(ev);
        }
      }
    }
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ChatError("The connection dropped before the answer finished. Please try again.");
  }
  if (!sawDone) throw new ChatError("The answer was cut off before it finished. Please try again.");
}

export async function sendFeedback(body: { question: string; answer: string; rating: 1 | -1; source_urls: string[] }) {
  const res = await fetch(`${API}/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(String(res.status));
}
