"use client";

// The question box. Sending opens the answer page for that question (/ask?q=…).

import { useRouter } from "next/navigation";
import { useState, type FormEvent } from "react";
import { MAX_CHARS } from "./data";

export default function AskBox({
  id,
  label,
  placeholder,
  lift = false,
  autoFocus = false,
  disabled = false,
}: {
  id: string;
  label: string;
  placeholder: string;
  lift?: boolean;
  autoFocus?: boolean;
  disabled?: boolean;
}) {
  const router = useRouter();
  const [q, setQ] = useState("");

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const question = q.trim();
    if (!question || disabled) return;
    setQ("");
    router.push(`/ask/?q=${encodeURIComponent(question)}`);
  };

  return (
    <form className={`askbox${lift ? " askbox--lift" : ""}`} onSubmit={submit} role="search">
      <label htmlFor={id} className="sr-only">
        {label}
      </label>
      <input
        id={id}
        value={q}
        onChange={(e) => setQ(e.target.value)}
        maxLength={MAX_CHARS}
        placeholder={placeholder}
        autoComplete="off"
        autoFocus={autoFocus}
      />
      <button type="submit" className="btn" disabled={disabled || !q.trim()}>
        Ask
      </button>
    </form>
  );
}
