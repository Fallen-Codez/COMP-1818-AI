const palette = ["#527a56", "#d59a51", "#8583b8", "#59a4a0", "#bd7792", "#beae58"];
const fieldSelect = document.querySelector("#field-select");
const algorithmSelect = document.querySelector("#algorithm-select");
const modelSelect = document.querySelector("#model-select");
const ndviInput = document.querySelector("#ndvi");
const ndmiInput = document.querySelector("#ndmi");
const canvas = document.querySelector("#scatter");
const context = canvas.getContext("2d");
const toast = document.querySelector("#toast");
let fieldData = null;
let prediction = null;
let requestNumber = 0;
let toastTimer;
let staticModelData = null;

function progressKey() {
  return `fieldnotes:${fieldSelect.value}:${algorithmSelect.value}:${modelSelect.value}`;
}

function loadProgress() {
  try {
    const saved = JSON.parse(localStorage.getItem(progressKey()) || "{}");
    return { points: Number(saved.points) || 0, found: Array.isArray(saved.found) ? saved.found : [] };
  } catch {
    return { points: 0, found: [] };
  }
}

function saveProgress(progress) {
  localStorage.setItem(progressKey(), JSON.stringify(progress));
  document.querySelector("#score").textContent = progress.points;
  document.querySelector("#discovery-count").textContent = `${progress.found.length} / ${fieldData?.clusters.length || 0} found`;
  const complete = fieldData && progress.found.length >= fieldData.clusters.length;
  document.querySelector("#badge").textContent = complete ? "🏆  Zone master" : progress.found.length ? "🌿  Zone scout" : "🌱  New explorer";
}

function showToast(message) {
  toast.textContent = message;
  toast.classList.add("visible");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove("visible"), 2200);
}

function updateSlider(input, output) {
  const ratio = (Number(input.value) - Number(input.min)) / (Number(input.max) - Number(input.min));
  input.style.background = `linear-gradient(to right, var(--green) 0%, var(--green) ${ratio * 100}%, #e6e9df ${ratio * 100}%, #e6e9df 100%)`;
  document.querySelector(output).textContent = Number(input.value).toFixed(2);
}

function setInputs(ndvi, ndmi) {
  ndviInput.value = Math.max(Number(ndviInput.min), Math.min(Number(ndviInput.max), ndvi)).toFixed(2);
  ndmiInput.value = Math.max(Number(ndmiInput.min), Math.min(Number(ndmiInput.max), ndmi)).toFixed(2);
  updateSlider(ndviInput, "#ndvi-value");
  updateSlider(ndmiInput, "#ndmi-value");
  predict();
}

async function loadField() {
  const current = ++requestNumber;
  const field = fieldSelect.value;
  const algorithm = algorithmSelect.value;
  const model = modelSelect.value;
  document.querySelector("#pixel-count").textContent = "Loading pixels…";
  document.querySelector("#zone-list").innerHTML = '<div class="skeleton"></div><div class="skeleton"></div><div class="skeleton"></div>';
  try {
    let result;
    if (staticModelData === null) {
      const response = await fetch(new URL("data/fields.json", document.baseURI));
      if (response.ok) {
        const data = await response.json();
        staticModelData = data.schema_version === 1 ? data : false;
      } else staticModelData = false;
    }
    if (staticModelData) {
      result = staticModelData[field]?.[algorithm]?.[model];
      if (!result) throw new Error("Static model data is missing this field or model.");
    } else {
      if (algorithm !== "kmeans") {
        throw new Error("Build static model data to explore Fuzzy C-means and GMM.");
      }
      const response = await fetch(`/api/field?field=${encodeURIComponent(field)}&model=${encodeURIComponent(model)}`);
      result = await response.json();
      if (!response.ok) throw new Error(result.error || "Unable to load field data.");
    }
    if (current !== requestNumber) return;
    fieldData = result;
    renderField();
    renderComparison();
    saveProgress(loadProgress());
    predict();
  } catch (error) {
    if (current !== requestNumber) return;
    document.querySelector("#pixel-count").textContent = "Data unavailable";
    document.querySelector("#zone-list").innerHTML = `<div class="error-message">${escapeHtml(error.message)}</div>`;
  }
}

function escapeHtml(text) {
  const element = document.createElement("span");
  element.textContent = text;
  return element.innerHTML;
}

function renderField() {
  if (!fieldData) return;
  const canPredict = algorithmSelect.value === "kmeans";
  document.querySelector(".playground-copy").textContent = canPredict
    ? "Try a new pixel with the trained K-means model, or compare its baseline and tuned clusters."
    : "Explore the saved cluster maps for this model. Switch to K-means to test new pixel values.";
  document.querySelector("#prediction-status").innerHTML = canPredict
    ? '<span class="live-dot"></span> Predicting with the trained K-means model'
    : "Showing real saved model assignments";
  document.querySelector("#pixel-count").textContent = `${fieldData.pixels} pixels · 10 m resolution`;
  const legend = document.querySelector("#legend");
  legend.innerHTML = fieldData.clusters.map((cluster, index) =>
    `<span class="legend-item"><span class="legend-dot" style="background:${palette[index % palette.length]}"></span>Zone ${cluster.id + 1}</span>`
  ).join("");
  const progress = loadProgress();
  document.querySelector("#zone-list").innerHTML = fieldData.clusters.map((cluster, index) => {
    const found = progress.found.includes(cluster.id);
    const percent = Math.round(cluster.count / fieldData.pixels * 100);
    const color = palette[index % palette.length];
    return `<div class="zone-row ${found ? "" : "locked"}">
      <span class="zone-name"><span class="zone-swatch" style="background:${color}"></span>Zone ${cluster.id + 1}${found ? " ✓" : ""}</span>
      <span class="zone-summary">${found ? `NDVI ${cluster.ndvi_mean.toFixed(2)} · NDMI ${cluster.ndmi_mean.toFixed(2)}` : "Discover to reveal profile"}</span>
      <span class="zone-bar-wrap"><span class="zone-bar"><span style="width:${percent}%;background:${color}"></span></span><small>${percent}%</small></span>
    </div>`;
  }).join("");
  drawChart();
}

function drawChart() {
  if (!fieldData || !canvas.clientWidth) return;
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  context.clearRect(0, 0, width, height);

  const pad = { left: 37, right: 14, top: 12, bottom: 28 };
  const plotWidth = width - pad.left - pad.right;
  const plotHeight = height - pad.top - pad.bottom;
  const xMin = -0.2, xMax = 1, yMin = -0.3, yMax = 0.5;
  const xPos = value => pad.left + (value - xMin) / (xMax - xMin) * plotWidth;
  const yPos = value => pad.top + (yMax - value) / (yMax - yMin) * plotHeight;

  context.font = '9px "DM Mono", monospace';
  context.textAlign = "right";
  context.textBaseline = "middle";
  for (let tick = -0.2; tick <= 0.5001; tick += 0.2) {
    const value = Number(tick.toFixed(1));
    const y = yPos(value);
    context.strokeStyle = "#23364b";
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(pad.left, y);
    context.lineTo(width - pad.right, y);
    context.stroke();
    context.fillStyle = "#8fa4bb";
    context.fillText(value.toFixed(1), pad.left - 8, y);
  }
  context.textAlign = "center";
  context.textBaseline = "top";
  for (let tick = 0; tick <= 1.0001; tick += 0.2) {
    const x = xPos(tick);
    context.strokeStyle = "#1b2d42";
    context.beginPath();
    context.moveTo(x, pad.top);
    context.lineTo(x, height - pad.bottom);
    context.stroke();
    context.fillStyle = "#8fa4bb";
    context.fillText(tick.toFixed(1), x, height - pad.bottom + 8);
  }
  context.save();
  context.translate(10, pad.top + plotHeight / 2);
  context.rotate(-Math.PI / 2);
  context.fillStyle = "#8fa4bb";
  context.textAlign = "center";
  context.font = '8px "DM Mono", monospace';
  context.fillText("NDMI", 0, 0);
  context.restore();

  for (const point of fieldData.points) {
    const index = fieldData.clusters.findIndex(cluster => cluster.id === point.cluster);
    context.beginPath();
    context.arc(xPos(point.ndvi), yPos(point.ndmi), 3.5, 0, Math.PI * 2);
    context.fillStyle = palette[index % palette.length] + "b8";
    context.fill();
    context.strokeStyle = "#fffefa";
    context.lineWidth = 1;
    context.stroke();
  }
  if (prediction) {
    const x = xPos(prediction.ndvi);
    const y = yPos(prediction.ndmi);
    context.beginPath();
    context.arc(x, y, 8, 0, Math.PI * 2);
    context.strokeStyle = "#19241d";
    context.lineWidth = 2;
    context.stroke();
    context.beginPath();
    context.arc(x, y, 3, 0, Math.PI * 2);
    context.fillStyle = "#fffefa";
    context.fill();
  }
}

function renderComparison() {
  const field = fieldSelect.value;
  const algorithm = algorithmSelect.value;
  let baseline = staticModelData?.[field]?.[algorithm]?.baseline;
  let tuned = staticModelData?.[field]?.[algorithm]?.tuned;

  if (!baseline || !tuned) {
    if (algorithm !== "kmeans") return;
    Promise.all(["baseline", "tuned"].map(async stage => {
      const response = await fetch(`/api/field?field=${encodeURIComponent(field)}&model=${stage}`);
      if (!response.ok) throw new Error("Unable to load baseline comparison.");
      return response.json();
    })).then(([before, after]) => {
      if (field !== fieldSelect.value || algorithm !== algorithmSelect.value) return;
      drawSpatialMap("before-map", before);
      drawSpatialMap("after-map", after);
      updateComparisonLabels(before, after);
    }).catch(error => {
      document.querySelector("#comparison-caption").textContent = error.message;
    });
    return;
  }

  drawSpatialMap("before-map", baseline);
  drawSpatialMap("after-map", tuned);
  updateComparisonLabels(baseline, tuned);
}

function updateComparisonLabels(before, after) {
  document.querySelector("#before-zones").textContent = `${before.clusters.length} zones · ${before.pixels} pixels`;
  document.querySelector("#after-zones").textContent = `${after.clusters.length} zones · ${after.pixels} pixels`;
  const name = { kmeans: "K-means", fcm: "Fuzzy C-means", gmm: "Gaussian mixture" }[algorithmSelect.value];
  document.querySelector("#comparison-caption").textContent =
    `${name} assignments for the same field pixels. Zone colors identify clusters within each view.`;
}

function drawSpatialMap(canvasId, data) {
  const mapCanvas = document.querySelector(`#${canvasId}`);
  const mapContext = mapCanvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const width = mapCanvas.clientWidth;
  const height = mapCanvas.clientHeight;
  if (!width || !height || !data.points.length) return;
  mapCanvas.width = Math.round(width * dpr);
  mapCanvas.height = Math.round(height * dpr);
  mapContext.setTransform(dpr, 0, 0, dpr, 0, 0);
  mapContext.clearRect(0, 0, width, height);
  mapContext.fillStyle = "rgba(6, 15, 28, .5)";
  mapContext.fillRect(0, 0, width, height);

  const rows = data.points.map(point => point.row);
  const cols = data.points.map(point => point.col);
  const minRow = Math.min(...rows), maxRow = Math.max(...rows);
  const minCol = Math.min(...cols), maxCol = Math.max(...cols);
  const padding = 12;
  const cell = Math.max(1, Math.min(
    (width - padding * 2) / (maxCol - minCol + 1),
    (height - padding * 2) / (maxRow - minRow + 1)
  ));
  const mapWidth = (maxCol - minCol + 1) * cell;
  const mapHeight = (maxRow - minRow + 1) * cell;
  const left = (width - mapWidth) / 2;
  const top = (height - mapHeight) / 2;
  for (const point of data.points) {
    const color = palette[point.cluster % palette.length];
    mapContext.fillStyle = color;
    mapContext.fillRect(
      left + (point.col - minCol) * cell,
      top + (point.row - minRow) * cell,
      Math.max(1, cell - 0.6),
      Math.max(1, cell - 0.6)
    );
  }
}

function predictNearest(predictor, values) {
  const scaled = values.map((value, index) =>
    (value - predictor.scaler.mean[index]) / predictor.scaler.scale[index]
  );
  const distances = predictor.centers.map(center =>
    center.reduce((sum, coordinate, index) => sum + (coordinate - scaled[index]) ** 2, 0)
  );
  return distances.indexOf(Math.min(...distances));
}

async function predict() {
  if (!fieldData) return;
  const ndvi = Number(ndviInput.value);
  const ndmi = Number(ndmiInput.value);
  updateSlider(ndviInput, "#ndvi-value");
  updateSlider(ndmiInput, "#ndmi-value");
  prediction = { ndvi, ndmi, cluster: null };
  drawChart();
  if (staticModelData && fieldData.prediction.kind === "comparison-only") {
    prediction = null;
    drawChart();
    document.querySelector("#prediction-name").textContent = "Map comparison";
    document.querySelector("#prediction-name").style.color = "var(--green)";
    document.querySelector("#prediction-detail").textContent =
      "Showing saved model assignments; switch to K-means to classify a test pixel.";
    document.querySelector("#prediction-badge").textContent = "MAP";
    return;
  }
  const current = ++requestNumber;
  try {
    let result;
    if (staticModelData) {
      const values = [ndvi, ndmi];
      const predictor = fieldData.prediction;
      const cluster = predictNearest(predictor, values);
      result = {
        cluster,
        profile: fieldData.clusters.find(item => item.id === cluster)
      };
      if (!result.profile) throw new Error("The trained model returned an unknown cluster.");
    } else {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ field: fieldData.field, model: fieldData.model, ndvi, ndmi })
      });
      result = await response.json();
      if (!response.ok) throw new Error(result.error || "Prediction failed.");
    }
    if (current !== requestNumber) return;
    prediction.cluster = result.cluster;
    const index = fieldData.clusters.findIndex(cluster => cluster.id === result.cluster);
    const cluster = result.profile;
    document.querySelector("#prediction-name").textContent = `Zone ${result.cluster + 1}`;
    document.querySelector("#prediction-name").style.color = palette[index % palette.length];
    document.querySelector("#prediction-detail").textContent = `NDVI ${cluster.ndvi_mean.toFixed(2)} · NDMI ${cluster.ndmi_mean.toFixed(2)} average`;
    document.querySelector("#prediction-badge").textContent = `0${result.cluster + 1}`;
    document.querySelector("#prediction-badge").style.color = palette[index % palette.length];
    document.querySelector(".prediction-marker").style.background = palette[index % palette.length];
    revealZone(result.cluster);
    drawChart();
  } catch (error) {
    if (current !== requestNumber) return;
    document.querySelector("#prediction-name").textContent = "Prediction unavailable";
    document.querySelector("#prediction-detail").textContent = error.message;
  }
}

function revealZone(cluster) {
  if (!fieldData) return;
  const progress = loadProgress();
  if (!progress.found.includes(cluster)) {
    progress.found.push(cluster);
    progress.points += 100;
    saveProgress(progress);
    renderField();
    showToast(`Zone ${cluster + 1} discovered! +100 XP`);
  }
}

function choosePoint(point) {
  setInputs(point.ndvi, point.ndmi);
}

ndviInput.addEventListener("input", () => { updateSlider(ndviInput, "#ndvi-value"); predict(); });
ndmiInput.addEventListener("input", () => { updateSlider(ndmiInput, "#ndmi-value"); predict(); });
fieldSelect.addEventListener("change", loadField);
algorithmSelect.addEventListener("change", loadField);
modelSelect.addEventListener("change", loadField);
document.querySelector("#surprise-btn").addEventListener("click", () => {
  if (!fieldData?.points.length) return;
  const point = fieldData.points[Math.floor(Math.random() * fieldData.points.length)];
  choosePoint(point);
  showToast("A mystery pixel, straight from the field ✦");
});
canvas.addEventListener("click", event => {
  if (!fieldData?.points.length) return;
  const bounds = canvas.getBoundingClientRect();
  const localX = event.clientX - bounds.left;
  const localY = event.clientY - bounds.top;
  const pad = { left: 37, right: 14, top: 12, bottom: 28 };
  const plotWidth = bounds.width - pad.left - pad.right;
  const plotHeight = bounds.height - pad.top - pad.bottom;
  const x = -0.2 + (localX - pad.left) / plotWidth * 1.2;
  const y = 0.5 - (localY - pad.top) / plotHeight * 0.8;
  const closest = fieldData.points.reduce((best, point) => {
    const distance = (point.ndvi - x) ** 2 + (point.ndmi - y) ** 2;
    return distance < best.distance ? { point, distance } : best;
  }, { point: null, distance: Infinity });
  if (closest.point && closest.distance < 0.02) choosePoint(closest.point);
});
window.addEventListener("resize", () => { drawChart(); renderComparison(); });
updateSlider(ndviInput, "#ndvi-value");
updateSlider(ndmiInput, "#ndmi-value");
loadField();

const starCanvas = document.querySelector("#starfield");
const starContext = starCanvas.getContext("2d");
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
let stars = [];
let pointer = { x: 0.5, y: 0.5 };
let starAnimationStarted = false;

function resizeStarfield() {
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  starCanvas.width = Math.round(window.innerWidth * ratio);
  starCanvas.height = Math.round(window.innerHeight * ratio);
  starContext.setTransform(ratio, 0, 0, ratio, 0, 0);
  stars = Array.from({ length: Math.max(55, Math.floor(window.innerWidth / 8)) }, () => ({
    x: Math.random() * window.innerWidth,
    y: Math.random() * window.innerHeight,
    radius: Math.random() * 1.25 + 0.3,
    phase: Math.random() * Math.PI * 2,
    speed: Math.random() * 0.0012 + 0.0003,
    depth: Math.random() * 0.7 + 0.3,
    mint: Math.random() > 0.8
  }));
  if (reducedMotion) drawStarfield(0);
  else if (!starAnimationStarted) {
    starAnimationStarted = true;
    window.requestAnimationFrame(drawStarfield);
  }
}

function drawStarfield(time) {
  const width = window.innerWidth;
  const height = window.innerHeight;
  starContext.clearRect(0, 0, width, height);
  for (const star of stars) {
    const drift = reducedMotion ? 0 : Math.sin(time * star.speed + star.phase) * 2;
    const parallaxX = reducedMotion ? 0 : (pointer.x - 0.5) * star.depth * 14;
    const parallaxY = reducedMotion ? 0 : (pointer.y - 0.5) * star.depth * 10;
    const alpha = 0.35 + (reducedMotion ? 0 : (Math.sin(time * star.speed + star.phase) + 1) * 0.3);
    starContext.beginPath();
    starContext.arc(star.x + parallaxX, star.y + drift + parallaxY, star.radius, 0, Math.PI * 2);
    starContext.fillStyle = star.mint
      ? `rgba(131, 232, 200, ${alpha})`
      : `rgba(211, 229, 255, ${alpha})`;
    starContext.fill();
  }
  if (!reducedMotion) window.requestAnimationFrame(drawStarfield);
}

window.addEventListener("pointermove", event => {
  pointer = { x: event.clientX / window.innerWidth, y: event.clientY / window.innerHeight };
});
window.addEventListener("resize", resizeStarfield);
resizeStarfield();
