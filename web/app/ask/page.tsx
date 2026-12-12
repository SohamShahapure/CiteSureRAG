// The answer page: /ask?q=…  The question comes from the URL, so it is read in the browser (Answer),
// inside Suspense as a static export needs.

import type { Metadata } from "next";
import { Suspense } from "react";
import { Footer, Header } from "../chrome";
import Answer from "./answer";

export const metadata: Metadata = { title: "Answer · CiteSure" };

export default function AskPage() {
  return (
    <div className="answer-page">
      <Header />
      <Suspense fallback={<main className="answer-main" />}>
        <Answer />
      </Suspense>
      <Footer />
    </div>
  );
}
