"use strict";

const byId = (id) => document.getElementById(id);
let config;
let previewUrl;
const timing = (ms) => Number.isFinite(ms) ? ms.toFixed(2) + " ms" : "—";

function showStatus(message, failed = false) {
  byId("status").textContent = message;
  byId("status").classList.toggle("failed", failed);
}

function showError(message = "") {
  byId("error").hidden = !message;
  byId("error").textContent = message;
}

async function request(path, options) {
  const response = await fetch(path, options);
  if (!response.headers.get("content-type")?.includes("json")) {
    throw new Error("Local server returned HTTP " + response.status);
  }
  const data = await response.json();
  if (!response.ok || data.success === false) {
    throw new Error(data.error || data.detail || "Could not process this scene.");
  }
  return data;
}

function simulatedSummary(answer) {
  if (config.runtime_mode !== "simulate") return answer;
  return answer.charAt(0).toUpperCase() + answer.slice(1).replace(/(\d+)x(\d+)/, "$1 × $2");
}

function renderTimings(values = {}) {
  byId("total").textContent = timing(values.total_ms);
  const stages = [
    ["Image capture", values.capture_image_ms],
    ["Speech input", values.capture_audio_ms + values.stt_ms],
    [config.runtime_mode === "simulate" ? "Image analysis" : "Vision model", values.vlm_ms],
    ["Queue response", values.tts_enqueue_ms],
  ];
  byId("stages").replaceChildren();
  for (const [name, ms] of stages) {
    const row = document.createElement("div");
    row.className = "row";
    const dt = document.createElement("dt");
    const dd = document.createElement("dd");
    dt.textContent = name;
    dd.textContent = timing(ms);
    row.append(dt, dd);
    byId("stages").append(row);
  }
}

function configureOptions() {
  const benchmark = byId("backend").value === "experiment1";
  byId("policyLabel").hidden = !benchmark;
  byId("debug").hidden = benchmark;
  byId("temperatureLabel").hidden = !byId("raw").checked;
  byId("hints").hidden = config.runtime_mode !== "vizcap" && !byId("raw").checked;
}

function resetScene() {
  const source = byId("source").value;
  const demo = source === "demo";
  const manual = source === "manual";
  byId("exampleLabel").hidden = !demo;
  byId("example").disabled = !demo;
  byId("uploadLabel").hidden = !manual;
  byId("upload").disabled = !manual;
  byId("upload").required = manual;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  const file = byId("upload").files[0];
  previewUrl = manual && file ? URL.createObjectURL(file) : null;
  const preview = byId("preview");
  preview.hidden = !demo && !previewUrl;
  byId("placeholder").hidden = !preview.hidden;
  byId("placeholder").textContent = manual ? "Choose an image to preview it here." : "The camera will capture a frame when you start.";
  preview.removeAttribute("src");
  if (demo) {
    preview.src = "/api/demo-image-file?name=" + encodeURIComponent(byId("example").value);
    preview.alt = byId("example").value === "harbour.png" ? "Illustration of a lighthouse and sailboat at sunset" : byId("example").value;
  } else if (previewUrl) {
    preview.src = previewUrl;
    preview.alt = file.name;
  }
  showError();
  showStatus("Ready");
  byId("diagnostics").hidden = true;
  byId("details").textContent = "";
  byId("question").textContent = config.mock_speech ? "Describe the scene." : "Ready for your question.";
  byId("answer").textContent = config.runtime_mode === "simulate"
    ? "Run the demo to measure lighting, visual detail and image size."
    : "Start a cycle to ask about this scene.";
  renderTimings();
}

async function start() {
  const [health, settings] = await Promise.all([request("/api/health"), request("/api/demo-images")]);
  config = settings;
  const simulated = config.runtime_mode === "simulate";
  byId("mode").textContent = simulated ? "Simulation · OpenCV" : "On device · " + config.runtime_mode;
  const speech = config.mock_speech ? "The question is simulated." : "Speak into the device microphone for " + config.record_seconds + " seconds after starting.";
  byId("intro").textContent = (simulated
    ? "OpenCV measures image features without running a vision-language model. "
    : "PrivaSee processes the image and question locally. ") + speech;
  byId("action").textContent = simulated ? "Run demo" : config.mock_speech ? "Run model" : "Capture and ask";
  byId("heading").textContent = simulated ? "Scene summary" : "Answer";
  if (config.image_source === "demo" && config.count) {
    byId("source").add(new Option("Sample image", "demo"));
    for (const name of config.images) byId("example").add(new Option(name, name));
  }
  if (config.image_source === "smart-camera") {
    byId("source").add(new Option("Device camera", "smart-camera"));
  } else {
    byId("source").add(new Option("Upload image", "manual"));
  }
  byId("options").hidden = simulated;
  byId("ocr").checked = config.vizcap_use_ocr_default;
  byId("yolo").checked = config.vizcap_use_yolo_default;
  configureOptions();
  resetScene();
  showStatus(health.startup_ok ? "Ready" : "Degraded", !health.startup_ok);
  if (!health.startup_ok) showError(health.startup_errors.join(" "));
  byId("controls").disabled = false;
}

byId("cycle").addEventListener("submit", async (event) => {
  event.preventDefault();
  const body = new FormData(event.currentTarget);
  byId("controls").disabled = true;
  showStatus("Running…");
  showError();
  byId("diagnostics").hidden = true;
  byId("answer").textContent = config.mock_speech ? "Processing image…" : "Listening on the device…";
  renderTimings();
  try {
    const result = await request("/api/cycle", {method: "POST", body});
    if (result.stt_text && !config.mock_speech) byId("question").textContent = result.stt_text;
    const answer = result.vlm_answer.replace(/^Simulation scene summary: /, "");
    byId("answer").textContent = simulatedSummary(answer);
    renderTimings(result.latency_ms);
    byId("details").textContent = result.vlm_prompt + "\n\n" + JSON.stringify(result.latency_ms, null, 2);
    byId("diagnostics").hidden = false;
    showStatus("Complete");
  } catch (error) {
    byId("answer").textContent = "Could not complete this cycle.";
    showError(error.message);
    showStatus("Try again", true);
  } finally {
    byId("controls").disabled = false;
  }
});

for (const id of ["source", "example", "upload"]) byId(id).addEventListener("change", resetScene);
for (const id of ["backend", "raw"]) byId(id).addEventListener("change", configureOptions);
start().catch((error) => {
  showStatus("Unavailable", true);
  showError(error.message);
});
