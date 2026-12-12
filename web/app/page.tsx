// CiteSure home: what it does and one question box, how it works, the results dashboard, then the FAQ.

import Link from "next/link";
import AskBox from "./ask-box";
import { Footer, Header } from "./chrome";
import {
  CHART_FLOOR,
  EXAMPLES,
  KPIS,
  LAY_COMPARE,
  LAY_FACTS,
  RUN_COST,
  RUN_DATE,
  RUN_QUESTIONS,
  SETUPS,
  TOPICS,
} from "./data";

const STEPS = [
  [
    "Find the right pages",
    `Reads your question in your words and in medical terms ("sugar" is "blood glucose"), searches ${TOPICS} MedlinePlus topics with both, and keeps the 5 closest sections.`,
  ],
  [
    "Check they really match",
    "Each section is scored against your question. If the best one scores under 0.65, it stops and says so.",
  ],
  [
    "Answer in plain words",
    "The answer uses only those sections and explains any medical term. A number after each claim opens the page it came from.",
  ],
];

const FAQS = [
  ["Is this medical advice?", "No. It's a learning project and it can be wrong. In an emergency, call your local emergency number."],
  ["Do I need to know medical words?", "No. Ask the way you would ask a friend. CiteSure also searches in medical terms and shows you what it searched for."],
  ["Where do the answers come from?", `Only from ${TOPICS} MedlinePlus topic pages on the heart, blood, diabetes and metabolism.`],
  ["Why did it refuse my question?", "None of its sources matched well enough. It won't guess, especially about doses or brands."],
  ["Can I type my own health details?", "Please don't. Questions go to an outside model. Ask about the condition, not yourself."],
];

const barWidth = (v: number) => `${Math.max(2, ((v - CHART_FLOOR) / (1 - CHART_FLOOR)) * 100).toFixed(0)}%`;

export default function Home() {
  return (
    <>
      <Header />
      <main>
        <section className="hero">
          <div className="wrap">
            <div className="read">
              <p className="eyebrow">Health questions · answered from {TOPICS} MedlinePlus topics</p>
              <h1>Health answers you can check.</h1>
              <p className="hero__lead">
                Ask about the heart, blood, diabetes or metabolism in your own words. Answers come in plain language,
                and every claim is numbered and links to the page it came from. If the sources don&apos;t cover it,
                CiteSure says so.
              </p>
              <AskBox id="q" label="Your health question" placeholder="e.g. Why does my sugar go up after meals?" lift />
              <div className="chips">
                <span className="chips__label">Try:</span>
                {EXAMPLES.map(([label, q]) => (
                  <Link key={label} className="chip" href={{ pathname: "/ask/", query: { q } }}>
                    {label}
                  </Link>
                ))}
              </div>
              <p className="note">For learning only, not medical advice. Please don&apos;t type personal details.</p>
            </div>
          </div>
        </section>

        <section id="how" className="band band--soft" aria-labelledby="how-h">
          <div className="wrap">
            <h2 id="how-h" className="h2">
              How it works
            </h2>
            <p className="lede">Three steps behind every answer.</p>
            <ol className="steps">
              {STEPS.map(([title, text], i) => (
                <li key={title} className="card step">
                  <div className="step__n" aria-hidden="true">
                    {i + 1}
                  </div>
                  <h3>{title}</h3>
                  <p>{text}</p>
                </li>
              ))}
            </ol>
          </div>
        </section>

        <section id="results" className="band" aria-labelledby="results-h">
          <div className="wrap">
            <div className="dash__head">
              <div>
                <h2 id="results-h" className="h2">
                  Results
                </h2>
                <p className="lede">
                  Tested on 100 questions written from the sources (71 for tuning, 29 held out), and 43 asked in
                  everyday words.
                </p>
              </div>
              <p className="note">Live run · {RUN_DATE}</p>
            </div>

            <div className="kpis">
              {KPIS.map((k) => (
                <div key={k.label} className="card kpi">
                  <p className="kpi__label">{k.label}</p>
                  <p className="kpi__value">
                    {k.value}
                    {k.of && <small> / {k.of}</small>}
                  </p>
                  <p className="kpi__sub">{k.sub}</p>
                </div>
              ))}
            </div>

            <div className="dash__row">
              <div className="card" style={{ overflow: "hidden" }}>
                <div className="panel__head">
                  <h3 className="panel__title">Search setups compared</h3>
                  <p className="panel__sub">
                    How often the right section is in the top 5 (Recall) and how high it ranks (MRR).
                  </p>
                </div>
                <div className="table-box">
                  <table className="table">
                    <thead>
                      <tr>
                        <th scope="col" style={{ width: "36%" }}>
                          Search
                        </th>
                        <th scope="col" style={{ width: "24%" }}>
                          Sections
                        </th>
                        <th scope="col" style={{ width: "12%" }}>
                          Rerank
                        </th>
                        <th scope="col" className="num" style={{ width: "14%" }}>
                          Recall@5
                        </th>
                        <th scope="col" className="num" style={{ width: "14%" }}>
                          MRR@5
                        </th>
                      </tr>
                    </thead>
                    <tbody>
                      {SETUPS.map(([search, sections, rerank, recall, mrr, , shipped], i) => (
                        <tr key={i} className={shipped ? "is-shipped" : undefined}>
                          <th scope="row">
                            {search}
                            {shipped && <span className="tag">In use</span>}
                          </th>
                          <td>{sections}</td>
                          <td>{rerank}</td>
                          <td className="num">{recall.toFixed(3)}</td>
                          <td className="num">{mrr.toFixed(3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="dash__side">
                <div className="card panel__body">
                  <h3 className="panel__title">Ranking quality (MRR@5)</h3>
                  <ul className="bars">
                    {SETUPS.map(([, , , , mrr, name, shipped]) => (
                      <li key={name} className={shipped ? "is-shipped" : undefined}>
                        <span className="bars__label">{name}</span>
                        <span className="bars__track" aria-hidden="true">
                          <span className="bars__fill" style={{ width: barWidth(mrr) }} />
                        </span>
                        <span className="bars__val">{mrr.toFixed(3)}</span>
                      </li>
                    ))}
                  </ul>
                  <p className="chart-note">Bars start at {CHART_FLOOR.toFixed(2)} so small gaps show.</p>
                </div>
                <div className="card panel__body facts2">
                  <div>
                    <p className="note">Cost of the full run</p>
                    <p className="big">{RUN_COST}</p>
                    <p className="chart-note">{RUN_QUESTIONS} questions, about ₹0.04 each</p>
                  </div>
                  <div>
                    <p className="note">Models</p>
                    <p className="models">
                      GPT-6 Luna writes
                      <br />
                      Claude Haiku 5.5 grades
                    </p>
                  </div>
                </div>
              </div>
            </div>

            <div className="card lay">
              <div className="panel__head">
                <h3 className="panel__title">Everyday words</h3>
                <p className="panel__sub">
                  43 questions asked the way people really ask, like &ldquo;when is there a spike in sugar level?&rdquo;
                </p>
              </div>
              <div className="lay__body">
                <div className="table-box">
                  <table className="table">
                    <thead>
                      <tr>
                        <th scope="col">Measure</th>
                        <th scope="col" className="num">
                          Without rewrite
                        </th>
                        <th scope="col" className="num">
                          With rewrite
                        </th>
                      </tr>
                    </thead>
                    <tbody>
                      {LAY_COMPARE.map(([m, before, after]) => (
                        <tr key={m}>
                          <th scope="row">{m}</th>
                          <td className="num">{before}</td>
                          <td className="num">
                            <strong>{after}</strong>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <ul className="lay__facts">
                  {LAY_FACTS.map(([v, l]) => (
                    <li key={l}>
                      <span className="big">{v}</span>
                      <span className="chart-note">{l}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        </section>

        <section id="faq" className="band band--line" aria-labelledby="faq-h">
          <div className="wrap faq">
            <h2 id="faq-h" className="h2">
              Questions
            </h2>
            <div>
              {FAQS.map(([q, a]) => (
                <div key={q} className="faq__item">
                  <h3>{q}</h3>
                  <p>{a}</p>
                </div>
              ))}
            </div>
          </div>
        </section>
      </main>
      <Footer />
    </>
  );
}
