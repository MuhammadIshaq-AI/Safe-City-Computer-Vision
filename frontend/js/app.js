const RING_CIRCUMFERENCE = 2 * Math.PI * 52;
const VIDEO_EXT = [".mp4", ".mov", ".avi", ".mkv", ".webm"];

const views = {
  upload: document.getElementById("view-upload"),
  processing: document.getElementById("view-processing"),
  results: document.getElementById("view-results"),
  error: document.getElementById("view-error"),
};

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const browseBtn = document.getElementById("browse-btn");
const startBtn = document.getElementById("start-btn");
const selectedFileEl = document.getElementById("selected-file");
const locationInput = document.getElementById("location");
const locationError = document.getElementById("location-error");
const serverStatus = document.getElementById("server-status");
const progressRing = document.getElementById("progress-ring-fill");
const progressPercent = document.getElementById("progress-percent");
const processingFilename = document.getElementById("processing-filename");
const statFrames = document.getElementById("stat-frames");
const statFps = document.getElementById("stat-fps");
const statHits = document.getElementById("stat-hits");
const statUnique = document.getElementById("stat-unique");
const platesList = document.getElementById("plates-list");
const resultVideo = document.getElementById("result-video");
const summaryList = document.getElementById("summary-list");
const resultsPlates = document.getElementById("results-plates");
const downloadBtn = document.getElementById("download-btn");
const errorMessage = document.getElementById("error-message");
const newUploadBtn = document.getElementById("new-upload-btn");
const retryBtn = document.getElementById("retry-btn");
const livePreview = document.getElementById("live-preview");
const liveWaiting = document.getElementById("live-waiting");
const liveFrameLabel = document.getElementById("live-frame-label");

let pollTimer = null;
let currentJobId = null;
let selectedFile = null;
let serverOnline = false;

function showView(name) {
  Object.entries(views).forEach(([key, el]) => {
    el.classList.toggle("hidden", key !== name);
  });
}

function setProgress(percent) {
  const clamped = Math.min(100, Math.max(0, percent));
  const offset = RING_CIRCUMFERENCE - (clamped / 100) * RING_CIRCUMFERENCE;
  progressRing.style.strokeDashoffset = offset;
  progressPercent.textContent = clamped;
}

function renderPlates(listEl, plates, emptyText = "No plates detected yet") {
  listEl.innerHTML = "";
  if (!plates || plates.length === 0) {
    const li = document.createElement("li");
    li.className = "plates-list__empty";
    li.textContent = emptyText;
    listEl.appendChild(li);
    return;
  }
  plates.forEach((plate) => {
    const li = document.createElement("li");
    li.textContent = plate;
    listEl.appendChild(li);
  });
}

function isVideoFile(file) {
  if (!file) return false;
  if (file.type && file.type.startsWith("video/")) return true;
  const name = (file.name || "").toLowerCase();
  return VIDEO_EXT.some((ext) => name.endsWith(ext));
}

function updateStartButton() {
  const hasLocation = locationInput.value.trim().length > 0;
  const canStart = Boolean(selectedFile) && hasLocation && serverOnline;
  startBtn.disabled = !canStart;
}

function setSelectedFile(file) {
  if (!isVideoFile(file)) {
    showError("Please select a valid video file (MP4, MOV, AVI, MKV).");
    return;
  }
  selectedFile = file;
  selectedFileEl.textContent = `Selected: ${file.name} (${(file.size / 1024 / 1024).toFixed(1)} MB)`;
  selectedFileEl.classList.remove("hidden");
  updateStartButton();
}

function validateLocation() {
  const ok = locationInput.value.trim().length > 0;
  locationError.classList.toggle("hidden", ok);
  locationInput.classList.toggle("field--invalid", !ok);
  updateStartButton();
  return ok;
}

function setServerStatus(state, message) {
  serverStatus.className = `server-status server-status--${state}`;
  serverStatus.textContent = message;
  serverOnline = state === "online";
  updateStartButton();
}

function startLiveStream(jobId) {
  liveWaiting.classList.remove("hidden");
  liveFrameLabel.textContent = "Frame 0";
  livePreview.onload = () => liveWaiting.classList.add("hidden");
  livePreview.onerror = () => {};
  livePreview.src = `/api/jobs/${jobId}/stream`;
}

function stopLiveStream() {
  livePreview.onload = null;
  livePreview.onerror = null;
  livePreview.removeAttribute("src");
  liveWaiting.classList.remove("hidden");
}

async function uploadAndProcess(file) {
  if (!validateLocation()) {
    locationInput.focus();
    return;
  }
  if (!serverOnline) {
    showError("Server is not running. Start it with: uvicorn src.server:app --host 0.0.0.0 --port 8000");
    return;
  }

  showView("processing");
  processingFilename.textContent = file.name;
  setProgress(0);
  statFrames.textContent = "0 / 0";
  statFps.textContent = "0 fps";
  statHits.textContent = "0";
  statUnique.textContent = "0";
  renderPlates(platesList, [], "Scanning frames…");
  stopLiveStream();
  startBtn.disabled = true;

  const form = new FormData();
  form.append("file", file);
  form.append("location", locationInput.value.trim());
  form.append("camera_id", document.getElementById("camera-id").value.trim());
  form.append("direction", document.getElementById("direction").value);

  let res;
  try {
    res = await fetch("/api/upload", { method: "POST", body: form });
  } catch {
    showError("Could not reach the server. Open http://localhost:8000 (not the HTML file directly).");
    return;
  }

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    const detail = err.detail;
    const msg = Array.isArray(detail)
      ? detail.map((d) => d.msg || String(d)).join("; ")
      : detail || "Upload failed.";
    showError(msg);
    return;
  }

  const { job_id } = await res.json();
  currentJobId = job_id;
  startLiveStream(job_id);
  pollJob(job_id);
}

function pollJob(jobId) {
  if (pollTimer) clearInterval(pollTimer);

  pollTimer = setInterval(async () => {
    let res;
    try {
      res = await fetch(`/api/jobs/${jobId}`);
    } catch {
      clearInterval(pollTimer);
      showError("Lost connection while processing.");
      return;
    }

    if (!res.ok) return;

    const job = await res.json();
    const p = job.progress || {};

    setProgress(p.percent || 0);
    statFrames.textContent = `${p.frame || 0} / ${p.total || "?"}`;
    liveFrameLabel.textContent = `Frame ${p.frame || 0}`;
    statFps.textContent = `${p.fps || 0} fps`;
    statHits.textContent = String(p.plate_hits || 0);
    statUnique.textContent = String((p.unique_plates || []).length);
    renderPlates(platesList, p.unique_plates, "Scanning frames…");

    if (job.status === "completed") {
      clearInterval(pollTimer);
      stopLiveStream();
      showResults(jobId, job);
    } else if (job.status === "failed") {
      clearInterval(pollTimer);
      stopLiveStream();
      showError(job.error || "Processing failed.");
    }
  }, 800);
}

function showResults(jobId, job) {
  showView("results");

  const videoUrl = `/api/jobs/${jobId}/video?t=${Date.now()}`;
  resultVideo.src = videoUrl;
  downloadBtn.href = videoUrl;

  const s = job.summary || {};
  summaryList.innerHTML = `
    <dt>Frames processed</dt><dd>${s.frames ?? "—"}</dd>
    <dt>Processing time</dt><dd>${s.elapsed_s ?? "—"}s</dd>
    <dt>Average speed</dt><dd>${s.fps ?? "—"} fps</dd>
    <dt>Plate reads</dt><dd>${s.plate_hits ?? "—"}</dd>
    <dt>Device</dt><dd>${s.device ?? "—"}</dd>
  `;

  renderPlates(resultsPlates, s.unique_plates || [], "No plates detected");
}

function showError(message) {
  showView("error");
  errorMessage.textContent = message;
  updateStartButton();
}

function handleFilePick(file) {
  if (!file) return;
  setSelectedFile(file);
}

// Dropzone events
browseBtn.addEventListener("click", (e) => {
  e.preventDefault();
  e.stopPropagation();
  fileInput.click();
});

startBtn.addEventListener("click", (e) => {
  e.preventDefault();
  e.stopPropagation();
  if (selectedFile) uploadAndProcess(selectedFile);
});

dropzone.addEventListener("click", (e) => {
  if (e.target === dropzone || e.target.closest(".dropzone__inner") === dropzone.querySelector(".dropzone__inner")) {
    if (!e.target.closest("button")) fileInput.click();
  }
});

fileInput.addEventListener("change", () => {
  handleFilePick(fileInput.files[0]);
});

locationInput.addEventListener("input", validateLocation);

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dropzone--active");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("dropzone--active");
});

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dropzone--active");
  handleFilePick(e.dataTransfer.files[0]);
});

newUploadBtn.addEventListener("click", reset);
retryBtn.addEventListener("click", reset);

function reset() {
  if (pollTimer) clearInterval(pollTimer);
  stopLiveStream();
  currentJobId = null;
  selectedFile = null;
  fileInput.value = "";
  selectedFileEl.classList.add("hidden");
  selectedFileEl.textContent = "No file selected";
  updateStartButton();
  resultVideo.removeAttribute("src");
  showView("upload");
}

// Health check on load
fetch("/api/health")
  .then((r) => {
    if (!r.ok) throw new Error("bad status");
    return r.json();
  })
  .then((data) => {
    const device = data.device ? ` · ${data.device}` : "";
    setServerStatus("online", `Server online${device}`);
    if (!data.weights_present) {
      setServerStatus("warn", "Server online but model weights missing — run python src/get_weights.py");
    }
    if (!data.models_loaded) {
      setServerStatus("warn", "Server online but models not loaded yet");
    }
  })
  .catch(() => {
    setServerStatus(
      "offline",
      "Server offline — run: uvicorn src.server:app --host 0.0.0.0 --port 8000 then open http://localhost:8000"
    );
  });

validateLocation();
