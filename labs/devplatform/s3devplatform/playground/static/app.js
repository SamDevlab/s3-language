"use strict";

const token = document.querySelector('meta[name="s3-api-token"]').content;
const byId = (id) => document.getElementById(id);
const exampleSelect = byId("example");
const sourceEditor = byId("source");
let examples = [];
let traceEvents = [];
let traceIndex = 0;
let currentTrace = null;

async function request(path, body) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-S3-DevPlatform-Token": token },
    body: JSON.stringify(body),
    cache: "no-store",
  });
  const data = await response.json();
  if (!response.ok && response.status !== 422) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}

function selectedExample() { return exampleSelect.value; }
function show(id, value) { byId(id).textContent = typeof value === "string" ? value : JSON.stringify(value, null, 2); }

async function loadExamples() {
  const response = await fetch("/api/examples", { headers: { "X-S3-DevPlatform-Token": token }, cache: "no-store" });
  if (!response.ok) throw new Error("Could not load curated examples");
  examples = (await response.json()).examples;
  for (const example of examples) {
    const option = document.createElement("option");
    option.value = example.id;
    option.textContent = `${example.id} · ${example.source_sha256.slice(0, 12)}`;
    exampleSelect.append(option);
  }
  exampleSelect.addEventListener("change", () => {
    traceEvents = [];
    traceIndex = 0;
    currentTrace = null;
    byId("download-trace").disabled = true;
    renderTrace();
    const example = examples.find((item) => item.id === selectedExample());
    if (example) {
      sourceEditor.value = example.source;
      byId("compiler-sha").textContent = example.compiler_sha;
      show("diagnostics", `Loaded curated example ${example.id}\nSHA-256 ${example.source_sha256}\nNo execution has occurred.`);
    }
  });
  exampleSelect.dispatchEvent(new Event("change"));
}

byId("analyze").addEventListener("click", async () => {
  show("diagnostics", "Compiling edited source (no execution)…");
  try {
    const result = await request("/api/analyze", { source: sourceEditor.value });
    byId("compiler-sha").textContent = result.compiler_sha;
    show("diagnostics", result.diagnostics || []);
    show("ir", result.ir ?? result.artifacts_unavailable ?? "Unavailable");
    show("assembly", result.assembly ?? result.artifacts_unavailable ?? "Unavailable");
  } catch (error) { show("diagnostics", error.message); }
});

byId("run").addEventListener("click", async () => {
  show("result", "Running selected immutable curated example…");
  try { show("result", await request("/api/run-curated", { example: selectedExample() })); }
  catch (error) { show("result", error.message); }
});

function renderTrace() {
  const event = traceEvents[traceIndex];
  byId("previous").disabled = traceIndex <= 0;
  byId("next").disabled = traceIndex >= traceEvents.length - 1;
  byId("trace-position").textContent = `${traceEvents.length ? traceIndex + 1 : 0} / ${traceEvents.length} · historical navigation`;
  show("trace-event", event || "No trace loaded");
}

byId("trace").addEventListener("click", async () => {
  show("trace-event", "Creating real trace from selected curated example…");
  try {
    const result = await request("/api/trace-curated", { example: selectedExample() });
    currentTrace = result.trace;
    traceEvents = result.trace.events;
    traceIndex = 0;
    byId("download-trace").disabled = false;
    byId("compiler-sha").textContent = result.trace.compiler_sha;
    renderTrace();
  } catch (error) { show("trace-event", error.message); }
});

byId("previous").addEventListener("click", () => { traceIndex = Math.max(0, traceIndex - 1); renderTrace(); });
byId("next").addEventListener("click", () => { traceIndex = Math.min(traceEvents.length - 1, traceIndex + 1); renderTrace(); });
byId("download-trace").addEventListener("click", () => {
  if (!currentTrace) return;
  const blob = new Blob([JSON.stringify(currentTrace, null, 2) + "\n"], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = `s3-trace-${currentTrace.trace_id.slice(0, 12)}.json`;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 0);
});

loadExamples().catch((error) => show("diagnostics", error.message));
