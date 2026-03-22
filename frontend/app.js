/**
 * DocuMind AI — Frontend Application Logic
 * Handles upload, pipeline processing, search, and document management.
 */

const API = "http://localhost:8000";

// ── Live timer ────────────────────────────────────────────────────────────────
let _timerInterval = null;
let _timerStart = null;

function startTimer() {
  _timerStart = Date.now();
  const el = document.getElementById("liveTimer");
  if (el) el.textContent = "0s";
  _timerInterval = setInterval(() => {
    const elapsed = Math.round((Date.now() - _timerStart) / 1000);
    if (el) el.textContent = elapsed + "s";
  }, 1000);
}

function stopTimer() {
  clearInterval(_timerInterval);
  _timerInterval = null;
}

// ── DOM refs ──────────────────────────────────────────────────────────────────
const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const browseBtn = document.getElementById("browseBtn");
const fileInfo = document.getElementById("fileInfo");
const fileName = document.getElementById("fileName");
const fileSize = document.getElementById("fileSize");
const clearFile = document.getElementById("clearFile");
const processBtn = document.getElementById("processBtn");
const progressCard = document.getElementById("progressCard");
const resultCard = document.getElementById("resultCard");
const errorCard = document.getElementById("errorCard");
const errorMsg = document.getElementById("errorMsg");
const retryBtn = document.getElementById("retryBtn");
const searchInput = document.getElementById("searchInput");
const topKSelect = document.getElementById("topKSelect");
const searchBtn = document.getElementById("searchBtn");
const searchResults = document.getElementById("searchResults");
const searchEmpty = document.getElementById("searchEmpty");
const refreshDocsBtn = document.getElementById("refreshDocsBtn");
const docsList = document.getElementById("docsList");
const statsInline = document.getElementById("statsInline");
const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");

// Analytics & Modal
const analyticsGrid = document.getElementById("analyticsGrid");
const analyticsBreakdown = document.getElementById("analyticsBreakdown");
const docModal = document.getElementById("docModal");
const modalDocTitle = document.getElementById("modalDocTitle");
const modalDocText = document.getElementById("modalDocText");
const closeModalBtn = document.getElementById("closeModalBtn");

if (closeModalBtn) {
  closeModalBtn.addEventListener("click", () => docModal.classList.add("hidden"));
}
docModal.addEventListener("click", (e) => {
  if (e.target === docModal) docModal.classList.add("hidden");
});

let selectedFile = null;
let currentUploadId = null;

// ── Health check ──────────────────────────────────────────────────────────────
async function checkHealth() {
  try {
    const res = await fetch(`${API}/health`, { signal: AbortSignal.timeout(8000) });
    if (res.ok) {
      statusDot.className = "status-dot online";
      statusText.textContent = "API Online";
      return true;
    }
  } catch {
    /* fall through */
  }
  statusDot.className = "status-dot offline";
  statusText.textContent = "API Offline";
  return false;
}

checkHealth();
setInterval(checkHealth, 15000);

// ── File selection ────────────────────────────────────────────────────────────
browseBtn.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) handleFile(fileInput.files[0]);
});

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});

dropZone.addEventListener("click", (e) => {
  if (e.target === browseBtn) return;
  fileInput.click();
});

function handleFile(file) {
  if (!file.name.toLowerCase().endsWith(".pdf")) {
    showError("Only PDF files are supported.");
    return;
  }
  selectedFile = file;
  fileName.textContent = file.name;
  fileSize.textContent = formatBytes(file.size);
  fileInfo.classList.remove("hidden");
  hideAllResultCards();
}

clearFile.addEventListener("click", () => {
  selectedFile = null;
  currentUploadId = null;
  fileInput.value = "";
  fileInfo.classList.add("hidden");
  hideAllResultCards();
});

retryBtn.addEventListener("click", () => {
  hideAllResultCards();
  if (selectedFile) fileInfo.classList.remove("hidden");
});

// ── Process pipeline ──────────────────────────────────────────────────────────
processBtn.addEventListener("click", runPipeline);

async function runPipeline() {
  if (!selectedFile) return;

  processBtn.disabled = true;
  hideAllResultCards();
  progressCard.classList.remove("hidden");
  resetSteps();
  startTimer();

  try {
    // ── Step 1: Upload ──────────────────────────────────────────────────────
    setStep("s-upload", "running", "Uploading…");
    const formData = new FormData();
    formData.append("file", selectedFile);

    const uploadRes = await fetch(`${API}/upload`, { method: "POST", body: formData });
    if (!uploadRes.ok) {
      const err = await uploadRes.json();
      throw new Error(err.detail || "Upload failed");
    }
    const uploadData = await uploadRes.json();
    currentUploadId = uploadData.upload_id;
    setStep("s-upload", "done", `${formatBytes(uploadData.file_size_bytes)}`);

    // ── Step 2–6: Process (calls all agents internally) ─────────────────────
    // Animate intermediate steps to indicate activity during long blocking call
    const intermediateSteps = ["s-ocr", "s-clean", "s-pii", "s-embed", "s-store"];
    const labels = ["Extracting text", "Cleaning text", "Detecting PII", "Generating embeddings", "Storing vectors"];

    // Animate OCR step with moving dots while the server is busy
    let animStep = 0;
    let dotCount = 0;
    const animInterval = setInterval(() => {
      const dots = ".".repeat((dotCount % 3) + 1);
      const elapsed = _timerStart ? Math.round((Date.now() - _timerStart) / 1000) : 0;
      if (animStep < intermediateSteps.length) {
        setStep(intermediateSteps[animStep], "running", labels[animStep] + dots + ` (${elapsed}s)`);
      }
      dotCount++;
      // Simulate step progression after expected durations for visual feedback
      if (animStep === 0 && elapsed > 8) { setStep("s-ocr", "running", `OCR${dots} (${elapsed}s)`); }
      if (animStep === 0 && elapsed > 20) { setStep("s-ocr", "running", `OCR${dots}, large doc (${elapsed}s)`); }
    }, 800);

    setStep(intermediateSteps[0], "running", labels[0] + "…");

    let processRes;
    try {
      processRes = await fetch(`${API}/process`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ upload_id: currentUploadId })
      });
    } finally {
      clearInterval(animInterval);
    }

    if (!processRes.ok) {
      const err = await processRes.json();
      throw new Error(err.detail || "Processing failed");
    }

    const result = await processRes.json();

    if (result.status === "error") {
      throw new Error(result.error || "Pipeline returned error status");
    }

    // Animate remaining steps as done based on result
    const steps = result.steps || {};

    updateStepFromResult("s-ocr", steps.ocr, `${steps.ocr?.pages ?? 0}pg, ${round1(steps.ocr?.duration_s)}s`);
    updateStepFromResult("s-clean", steps.cleaning, `${steps.cleaning?.reduction_pct ?? 0}% reduced, ${round1(steps.cleaning?.duration_s)}s`);
    updateStepFromResult("s-pii", steps.pii_redaction, `${steps.pii_redaction?.total_redacted ?? 0} items, ${round1(steps.pii_redaction?.duration_s)}s`);
    updateStepFromResult("s-embed", steps.embedding, `${steps.embedding?.num_embeddings ?? 0} vectors [${steps.embedding?.embedding_dim ?? 0}d], ${round1(steps.embedding?.duration_s)}s`);
    updateStepFromResult("s-store", steps.vector_storage, `${steps.vector_storage?.chunks_stored ?? 0} chunks stored, ${round1(steps.vector_storage?.duration_s)}s`);

    // Show result card
    await delay(400);
    progressCard.classList.add("hidden");
    stopTimer();
    showResult(result);
    refreshDocs();

  } catch (err) {
    stopTimer();
    progressCard.classList.add("hidden");
    showError(err.message || "An unexpected error occurred.");
  } finally {
    processBtn.disabled = false;
  }
}

function updateStepFromResult(stepId, stepData, statusText) {
  if (!stepData || stepData.error) {
    setStep(stepId, "error", stepData?.error || "failed");
  } else {
    setStep(stepId, "done", statusText);
  }
}

// ── Step Helpers ──────────────────────────────────────────────────────────────
function resetSteps() {
  ["s-upload", "s-ocr", "s-clean", "s-pii", "s-embed", "s-store"].forEach(id => {
    setStep(id, "pending", "");
  });
}

function setStep(id, state, text) {
  const el = document.getElementById(id);
  if (!el) return;
  const dot = el.querySelector(".step-dot");
  const status = el.querySelector(".step-status");
  dot.className = `step-dot ${state}`;
  status.textContent = text;
}

// ── Result display ────────────────────────────────────────────────────────────
function showResult(result) {
  resultCard.classList.remove("hidden");

  // Time
  document.getElementById("resultTime").textContent =
    `Total: ${result.total_duration_s ?? "—"}s`;

  // Metrics
  const steps = result.steps || {};
  const metricsGrid = document.getElementById("metricsGrid");
  metricsGrid.innerHTML = "";

  const metrics = [
    { label: "Pages", value: steps.ocr?.pages ?? "—" },
    { label: "OCR Method", value: (steps.ocr?.method ?? "—").toUpperCase() },
    { label: "Chars Extracted", value: fmtNum(steps.ocr?.chars_extracted) },
    { label: "PII Redacted", value: steps.pii_redaction?.total_redacted ?? 0 },
    { label: "Chunks", value: steps.chunking?.num_chunks ?? "—" },
    { label: "Embedding Dim", value: steps.embedding?.embedding_dim ?? "—" },
    { label: "Total in Store", value: steps.vector_storage?.collection_total ?? "—" },
    { label: "Process Time", value: `${result.total_duration_s ?? "—"}s` },
  ];

  metrics.forEach(m => {
    const card = document.createElement("div");
    card.className = "metric-card";
    card.innerHTML = `<div class="metric-value">${m.value}</div><div class="metric-label">${m.label}</div>`;
    metricsGrid.appendChild(card);
  });

  // PII findings
  const piiSection = document.getElementById("piiSection");
  const piiBadges = document.getElementById("piiBadges");
  const summary = steps.pii_redaction?.summary || {};
  const piiTypes = Object.entries(summary);

  if (piiTypes.length > 0) {
    piiSection.classList.remove("hidden");
    piiBadges.innerHTML = "";
    piiTypes.forEach(([type, count]) => {
      const badge = document.createElement("div");
      badge.className = "pii-badge";
      badge.textContent = `${type} ×${count}`;
      piiBadges.appendChild(badge);
    });
  } else {
    piiSection.classList.add("hidden");
  }

  // Text preview — highlight [REDACTED] markers
  const preview = document.getElementById("textPreview");
  let rawPreview = result.redacted_text_preview || "(No preview available)";
  // Escape HTML then highlight
  rawPreview = escapeHtml(rawPreview);
  rawPreview = rawPreview.replace(/\[(\w+)_REDACTED\]/g,
    '<span style="color:#f59e0b;font-weight:600">[$1_REDACTED]</span>');
  preview.innerHTML = rawPreview;
}

// ── Error display ─────────────────────────────────────────────────────────────
function showError(msg) {
  errorCard.classList.remove("hidden");
  errorMsg.textContent = msg;
}

function hideAllResultCards() {
  resultCard.classList.add("hidden");
  errorCard.classList.add("hidden");
  progressCard.classList.add("hidden");
}

// ── Search ────────────────────────────────────────────────────────────────────
searchBtn.addEventListener("click", runSearch);
searchInput.addEventListener("keydown", e => { if (e.key === "Enter") runSearch(); });

async function runSearch() {
  const q = searchInput.value.trim();
  if (!q) return;

  searchBtn.disabled = true;
  searchBtn.textContent = "Searching…";
  searchResults.classList.add("hidden");
  searchEmpty.hidden = true;

  try {
    const topK = parseInt(topKSelect.value) || 5;
    const url = `${API}/search?q=${encodeURIComponent(q)}&top_k=${topK}`;
    const res = await fetch(url);

    if (!res.ok) {
      const err = await res.json();
      alert(`Search error: ${err.detail}`);
      return;
    }

    const data = await res.json();

    if (!data.results || data.results.length === 0) {
      searchEmpty.hidden = false;
      return;
    }

    searchResults.innerHTML = "";
    data.results.forEach((item, i) => {
      const score = item.score || 0;
      const scoreClass = score >= 0.7 ? "high" : score >= 0.4 ? "medium" : "low";
      const meta = item.metadata || {};

      const div = document.createElement("div");
      div.className = "result-item";
      div.innerHTML = `
        <div class="result-item-header">
          <span class="result-doc-id">📄 ${meta.doc_id || "unknown"}</span>
          <span class="result-score ${scoreClass}">score: ${(score * 100).toFixed(1)}%</span>
        </div>
        <div class="result-text">${escapeHtml(item.text || "").replace(/\[(\w+)_REDACTED\]/g,
        '<span style="color:#f59e0b;font-weight:600">[$1_REDACTED]</span>')}</div>
        <div class="result-chunk-meta">chunk ${meta.chunk_index ?? i} / ${meta.chunk_count ?? "?"} | ${meta.ocr_method || ""}</div>
      `;
      searchResults.appendChild(div);
    });

    searchResults.classList.remove("hidden");

  } catch (err) {
    alert(`Search failed: ${err.message}`);
  } finally {
    searchBtn.disabled = false;
    searchBtn.textContent = "Search";
  }
}

// ── Documents ─────────────────────────────────────────────────────────────────
refreshDocsBtn.addEventListener("click", refreshDocs);

async function refreshDocs() {
  refreshDocsBtn.disabled = true;
  refreshDocsBtn.textContent = "Loading…";

  try {
    const [docsRes, statsRes, analyticsRes] = await Promise.all([
      fetch(`${API}/documents`),
      fetch(`${API}/stats`),
      fetch(`${API}/analytics`)
    ]);

    const docsData = docsRes.ok ? await docsRes.json() : { documents: [] };
    const statsData = statsRes.ok ? await statsRes.json() : {};
    const analyticsData = analyticsRes.ok ? await analyticsRes.json() : null;

    statsInline.textContent =
      `${statsData.total_chunks ?? 0} total chunks · ${statsData.collection_name ?? "documind_docs"}`;

    renderDocsList(docsData.documents || []);

    if (analyticsData) renderAnalytics(analyticsData);

  } catch (err) {
    docsList.innerHTML = `<p class="docs-empty">Could not load documents: ${err.message}</p>`;
  } finally {
    refreshDocsBtn.disabled = false;
    refreshDocsBtn.textContent = "↻ Refresh";
  }
}

function renderDocsList(docs) {
  if (docs.length === 0) {
    docsList.innerHTML = `<div class="docs-empty">No documents stored yet. Upload and process a PDF to get started.</div>`;
    return;
  }

  docsList.innerHTML = "";
  docs.forEach(docId => {
    const row = document.createElement("div");
    row.className = "doc-item";
    row.innerHTML = `
      <span class="doc-icon">📄</span>
      <span class="doc-id">${escapeHtml(docId)}</span>
      <div class="doc-actions">
        <button class="btn-icon-only" onclick="viewDoc('${escapeHtml(docId)}')" title="View Doc">👁️</button>
        <button class="btn-icon-only" onclick="searchForDoc('${escapeHtml(docId)}')" title="Search this doc">🔎</button>
        <button class="btn-icon-only del" onclick="deleteDoc('${escapeHtml(docId)}')" title="Delete">🗑</button>
      </div>
    `;
    docsList.appendChild(row);
  });
}

function searchForDoc(docId) {
  searchInput.value = docId;
  document.getElementById("search-section").scrollIntoView({ behavior: "smooth" });
}

async function viewDoc(docId) {
  modalDocTitle.textContent = "Loading...";
  modalDocText.textContent = "Fetching document context from ChromaDB...";
  docModal.classList.remove("hidden");

  try {
    const res = await fetch(`${API}/docs/${encodeURIComponent(docId)}`);
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();

    modalDocTitle.textContent = data.doc_id;
    let text = escapeHtml(data.text || "(empty)");
    text = text.replace(/\[(\w+)_REDACTED\]/g, '<span style="color:#f59e0b;font-weight:600">[$1_REDACTED]</span>');
    modalDocText.innerHTML = text;
  } catch (err) {
    modalDocText.textContent = `Error loading document: ${err.message}`;
  }
}

function renderAnalytics(data) {
  if (!analyticsGrid) return;
  analyticsGrid.innerHTML = `
    <div class="metric-card"><div class="metric-value">${data.total_documents}</div><div class="metric-label">Total Documents</div></div>
    <div class="metric-card"><div class="metric-value">${data.total_chunks}</div><div class="metric-label">Total Chunks</div></div>
    <div class="metric-card"><div class="metric-value">${data.total_pii_redacted}</div><div class="metric-label">Total PII Redacted</div></div>
  `;

  if (analyticsBreakdown) {
    analyticsBreakdown.innerHTML = "";
    Object.entries(data.pii_breakdown || {}).sort((a, b) => b[1] - a[1]).forEach(([type, count]) => {
      analyticsBreakdown.innerHTML += `
        <div class="analytics-bar">
           <span>${type.replace("_REDACTED", "").replace("[", "").replace("]", "")}</span>
           <strong>${count}</strong>
        </div>`;
    });
  }
}

async function deleteDoc(docId) {
  if (!confirm(`Delete all data for "${docId}" from ChromaDB?`)) return;

  try {
    const res = await fetch(`${API}/docs/${encodeURIComponent(docId)}`, { method: "DELETE" });
    if (res.ok) {
      refreshDocs();
    } else {
      const err = await res.json();
      alert(`Delete failed: ${err.detail}`);
    }
  } catch (err) {
    alert(`Delete error: ${err.message}`);
  }
}

// Load docs on page load
refreshDocs();

// ── Utilities ─────────────────────────────────────────────────────────────────
function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(2)} MB`;
}

function fmtNum(n) {
  if (n == null) return "—";
  return n.toLocaleString();
}

function round1(v) {
  if (v == null) return "—";
  return parseFloat(v).toFixed(2);
}

function escapeHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function delay(ms) { return new Promise(r => setTimeout(r, ms)); }
