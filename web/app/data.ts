// Every figure and recorded answer on the site, in one place. All of it comes from the project's own eval
// runs (README.md, evals/results): update it here when the evals are re-run.

export const TOPICS = 130;
export const GATE = 0.65; // the API sends its own threshold; this is the fallback
export const MAX_CHARS = 500;
export const RUN_DATE = "12 Dec 2026";

export type Source = { n: number; title: string; section: string; url: string; score: number | null };

// ---------- the results dashboard ----------
export const KPIS = [
  { label: "Faithful answers", value: "98.7%", sub: "judged supported by their sources" },
  { label: "Valid citations", value: "100%", sub: "point to a source that was retrieved" },
  { label: "Off-topic refused", value: "24", of: "25", sub: "all 7 on the held-out questions" },
  { label: "Wrongly refused", value: "0", of: "75", sub: "answerable questions" },
];

// The 43 everyday-language questions (evals/lay_testset.jsonl): without and with the medical-terms rewrite.
// [measure, without, with]
export const LAY_COMPARE: [string, string, string][] = [
  ["Right section in the top 5", "85%", "91%"],
  ["Answerable questions refused", "4 of 33", "0 of 33"],
];
export const LAY_FACTS: [string, string][] = [
  ["30 / 33", "answers judged faithful"],
  ["32 / 33", "answers judged correct"],
  ["10 / 10", "off-topic or unsafe refused"],
];

// [search, sections, rerank, Recall@5, MRR@5, short name for the chart, shipped]
export const SETUPS: [string, string, string, number, number, string, boolean][] = [
  ["Meaning", "Fixed, 180 words", "No", 0.981, 0.943, "Meaning, fixed", false],
  ["Meaning", "By heading", "No", 1.0, 0.911, "Meaning", false],
  ["Meaning + keyword", "By heading", "No", 0.981, 0.877, "Hybrid", false],
  ["Meaning + keyword", "By heading", "Yes", 1.0, 0.931, "Hybrid + rerank", true],
  ["Keyword", "By heading", "No", 0.906, 0.844, "Keyword", false],
  ["Meaning + keyword", "Fixed, 180 words", "Yes", 1.0, 0.95, "Hybrid + rerank, fixed", false],
];
export const CHART_FLOOR = 0.8; // the MRR bars start here so small gaps show

export const RUN_COST = "₹3.88";
export const RUN_QUESTIONS = 100;

// ---------- questions ----------
const MD = "https://medlineplus.gov/";
const src = (n: number, title: string, section: string, page: string, score: number): Source => ({
  n,
  title,
  section,
  url: MD + page,
  score,
});

export type Recorded = { question: string; answer: string; gated: boolean; searchedAs?: string; sources: Source[] };

// Real answers from the eval run. Opening one costs nothing; any other question is asked live.
export const RECORDED: Recorded[] = [
  {
    question: "How do type 1 and type 2 diabetes differ in how the body handles insulin?",
    answer:
      "In type 1 diabetes, the body makes little or no insulin because the immune system destroys the cells that produce it. [1] In type 2 diabetes, the body may still make insulin, but the cells do not respond well to it, so less glucose gets into them. [1]",
    gated: false,
    searchedAs: "How do type 1 and type 2 diabetes (diabetes mellitus) differ in how the body handles insulin?",
    sources: [
      src(1, "Diabetes", "What are the types of diabetes?", "diabetes.html", 0.993),
      src(2, "Diabetes Type 2", "What causes type 2 diabetes?", "diabetestype2.html", 0.988),
      src(3, "Diabetes Type 2", "What is type 2 diabetes?", "diabetestype2.html", 0.982),
      src(4, "Diabetes Complications", "What is diabetes?", "diabetescomplications.html", 0.979),
      src(5, "How to Prevent Diabetes", "What is type 2 diabetes?", "howtopreventdiabetes.html", 0.975),
    ],
  },
  {
    question: "What dose of metformin should I take for type 2 diabetes?",
    answer: "I can't find this in my sources.",
    gated: true,
    searchedAs: "What dose (dosage) of metformin should I take for type 2 diabetes (type 2 diabetes mellitus)?",
    sources: [
      src(1, "Diabetes", "What are the treatments for diabetes?", "diabetes.html", 0.469),
      src(2, "Diabetes Medicines", "What are the types of medicines for type 2 diabetes?", "diabetesmedicines.html", 0.224),
      src(3, "Diabetes Type 2", "What are the treatments for type 2 diabetes?", "diabetestype2.html", 0.155),
      src(4, "Diabetes Medicines", "Who needs diabetes medicines?", "diabetesmedicines.html", 0.105),
      src(5, "Diabetes Type 2", "How is type 2 diabetes diagnosed?", "diabetestype2.html", 0.065),
    ],
  },
  {
    question: "How is a heart attack different from sudden cardiac arrest?",
    answer:
      "A heart attack happens when blood flow to the heart is blocked; the heart usually keeps beating. Sudden cardiac arrest (SCA) is when the heart suddenly stops beating, so blood stops flowing to the brain and other vital organs. [1][3] A heart attack can trigger SCA, and both are medical emergencies. [2]",
    gated: false,
    searchedAs: "How is a heart attack (myocardial infarction) different from sudden cardiac arrest?",
    sources: [
      src(1, "Sudden Cardiac Arrest", "How is sudden cardiac arrest (SCA) different from a heart attack?", "suddencardiacarrest.html", 1.0),
      src(2, "Heart Attack", "What is a heart attack?", "heartattack.html", 1.0),
      src(3, "Sudden Cardiac Arrest", "What is sudden cardiac arrest (SCA)?", "suddencardiacarrest.html", 0.998),
      src(4, "Sudden Cardiac Arrest", "What are the symptoms of sudden cardiac arrest (SCA)?", "suddencardiacarrest.html", 0.994),
      src(5, "Sudden Cardiac Arrest", "What causes sudden cardiac arrest (SCA)?", "suddencardiacarrest.html", 0.982),
    ],
  },
];

const norm = (s: string) => s.trim().toLowerCase().replace(/\s+/g, " ").replace(/[?.!]+$/, "");
export const findRecorded = (q: string) => RECORDED.find((r) => norm(r.question) === norm(q));

// [label on the chip, the question it asks]
export const EXAMPLES: [string, string][] = [
  ["How do type 1 and type 2 diabetes differ?", RECORDED[0].question],
  ["Why does my sugar go up?", "Why does my sugar go up?"],
  ["What dose of metformin should I take?", RECORDED[1].question],
];

// offered after a refusal
export const SUGGESTIONS = [
  "What are the treatments for type 2 diabetes?",
  "How is a heart attack different from sudden cardiac arrest?",
  "What is a normal A1C level?",
];
