const DIRECTION_LABELS = {
  departing: "Departed / Left",
  arriving: "Arrived / Entered",
  passing: "Passing through",
};

const searchForm = document.getElementById("search-form");
const sightingsBody = document.getElementById("sightings-body");
const resultsCount = document.getElementById("results-count");
const locationList = document.getElementById("location-list");
const clearBtn = document.getElementById("clear-btn");

function formatTime(iso) {
  if (!iso) return "—";
  try {
    return new Date(iso).toLocaleString();
  } catch {
    return iso;
  }
}

function formatVideoTime(start, end) {
  if (start == null) return "—";
  const fmt = (s) => {
    const m = Math.floor(s / 60);
    const sec = Math.floor(s % 60);
    return `${m}:${String(sec).padStart(2, "0")}`;
  };
  if (end != null && end !== start) {
    return `${fmt(start)} – ${fmt(end)}`;
  }
  return fmt(start);
}

function renderRows(sightings) {
  sightingsBody.innerHTML = "";
  if (!sightings.length) {
    sightingsBody.innerHTML =
      '<tr><td colspan="8" class="table-empty">No sightings match your search.</td></tr>';
    return;
  }

  sightings.forEach((s) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><span class="plate-tag">${s.plate_number}</span></td>
      <td>${s.location_name}</td>
      <td>${s.camera_id || "—"}</td>
      <td><span class="direction-tag direction-tag--${s.direction}">${DIRECTION_LABELS[s.direction] || s.direction}</span></td>
      <td class="mono">${formatTime(s.first_seen_at)}</td>
      <td class="mono">${formatTime(s.last_seen_at)}</td>
      <td class="mono">${formatVideoTime(s.video_time_start_s, s.video_time_end_s)}</td>
      <td class="mono truncate" title="${s.source_filename || ""}">${s.source_filename || "—"}</td>
    `;
    sightingsBody.appendChild(tr);
  });
}

async function loadStats() {
  try {
    const res = await fetch("/api/police/stats");
    const data = await res.json();
    document.getElementById("stat-total").textContent = data.total_sightings ?? 0;
    document.getElementById("stat-plates").textContent = data.unique_plates ?? 0;
    document.getElementById("stat-locations").textContent = data.locations ?? 0;
  } catch {
    /* ignore */
  }
}

async function loadLocations() {
  try {
    const res = await fetch("/api/police/locations");
    const data = await res.json();
    locationList.innerHTML = "";
    (data.locations || []).forEach((loc) => {
      const opt = document.createElement("option");
      opt.value = loc;
      locationList.appendChild(opt);
    });
  } catch {
    /* ignore */
  }
}

function toIsoLocal(dtLocal) {
  if (!dtLocal) return null;
  return new Date(dtLocal).toISOString();
}

async function searchSightings(params = {}) {
  const qs = new URLSearchParams();
  if (params.plate) qs.set("plate", params.plate);
  if (params.location) qs.set("location", params.location);
  if (params.direction) qs.set("direction", params.direction);
  if (params.from) qs.set("from", params.from);
  if (params.to) qs.set("to", params.to);

  const res = await fetch(`/api/police/sightings?${qs}`);
  if (!res.ok) throw new Error("Search failed");
  return res.json();
}

async function runSearch(formValues) {
  sightingsBody.innerHTML =
    '<tr><td colspan="8" class="table-empty">Searching…</td></tr>';

  try {
    const data = await searchSightings(formValues);
    renderRows(data.sightings || []);
    resultsCount.textContent = `${data.count} record(s) found`;
    loadStats();
  } catch {
    sightingsBody.innerHTML =
      '<tr><td colspan="8" class="table-empty">Could not reach the database.</td></tr>';
    resultsCount.textContent = "";
  }
}

searchForm.addEventListener("submit", (e) => {
  e.preventDefault();
  runSearch({
    plate: document.getElementById("search-plate").value.trim() || undefined,
    location: document.getElementById("search-location").value.trim() || undefined,
    direction: document.getElementById("search-direction").value || undefined,
    from: toIsoLocal(document.getElementById("search-from").value),
    to: toIsoLocal(document.getElementById("search-to").value),
  });
});

clearBtn.addEventListener("click", () => {
  searchForm.reset();
  runSearch({});
});

loadStats();
loadLocations();
runSearch({});
