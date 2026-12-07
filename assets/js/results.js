"use strict";
(() => {
  const root = document.querySelector("[data-classifier-chart]");
  if (!root) return;
  const status = root.querySelector(".chart-status");
  const group = root.querySelector("#feature-select");
  const metric = root.querySelector("#metric-select");
  const bars = root.querySelector("[data-chart-bars]");
  const names = { test_accuracy: "test accuracy", roc_auc: "ROC AUC", f1: "F1 score", precision: "precision", recall: "recall" };
  let rows;
  try {
    rows = JSON.parse(document.getElementById("research-chart-data").textContent).classifiers;
    if (!Array.isArray(rows) || rows.length === 0 || rows.some(row => !row.classifier || Object.keys(names).some(key => !Number.isFinite(row[key]) || row[key] < 0 || row[key] > 1))) throw new Error("Invalid chart data");
  } catch (_) {
    status.textContent = "Interactive data is unavailable. Use the static chart, exact results table, or original CSV below.";
    return;
  }
  function render() {
    const selected = rows.filter(row => row.set_key === group.value);
    if (!selected.length) return;
    const best = Math.max(...selected.map(row => row[metric.value]));
    const axis = document.createElement("div");
    axis.className = "chart-axis";
    axis.setAttribute("aria-hidden", "true");
    ["0", metric.value === "test_accuracy" || metric.value === "roc_auc" ? "0.50 chance" : "0.50", "1.00"].forEach(label => {
      const span = document.createElement("span"); span.textContent = label; axis.append(span);
    });
    bars.replaceChildren(axis);
    selected.forEach(row => {
      const item = document.createElement("div");
      item.className = "bar-row" + (row[metric.value] === best ? " best" : "");
      const label = document.createElement("div"); label.className = "bar-label"; label.textContent = row.classifier;
      const track = document.createElement("div"); track.className = "bar-track"; track.setAttribute("aria-hidden", "true");
      const fill = document.createElement("span"); fill.className = "bar-fill"; fill.style.setProperty("--bar-value", `${row[metric.value] * 100}%`); track.append(fill);
      const value = document.createElement("strong"); value.className = "bar-value";
      value.textContent = metric.value === "test_accuracy" ? `${(row[metric.value] * 100).toFixed(2)}%` : row[metric.value].toFixed(3);
      item.append(label, track, value); bars.append(item);
    });
    bars.classList.toggle("no-chance-baseline", !["test_accuracy", "roc_auc"].includes(metric.value));
    bars.setAttribute("aria-label", `${names[metric.value]} for ${selected[0].label}`);
    status.textContent = `${selected[0].label} · ${names[metric.value]} · highest displayed score: ${selected.find(row => row[metric.value] === best).classifier}. All values use the same current test set; these are observed comparisons.`;
  }
  group.disabled = false; metric.disabled = false;
  group.addEventListener("change", render); metric.addEventListener("change", render);
  render();
})();

(() => {
  const root = document.querySelector("[data-noise-chart]");
  if (!root) return;
  const metric = root.querySelector("#noise-metric");
  const bars = root.querySelector("[data-noise-bars]");
  const status = root.querySelector(".chart-status");
  const names = {test_accuracy: "test accuracy", roc_auc: "ROC AUC", f1: "F1 score", precision: "precision", recall: "recall"};
  const groups = ["spectral", "noise_all", "spectral_noise"];
  let rows;
  try {
    rows = JSON.parse(document.getElementById("research-chart-data").textContent).noise.filter(row => groups.includes(row.set_key));
    if (rows.length !== 6 || rows.some(row => Object.keys(names).some(key => !Number.isFinite(row[key]) || row[key] < 0 || row[key] > 1) || !Number.isFinite(row.accuracy_ci_low) || !Number.isFinite(row.accuracy_ci_high))) throw new Error("Invalid fusion data");
  } catch (_) {
    status.textContent = "Interactive data is unavailable. The static fusion chart, exact table, and CSV remain available.";
    return;
  }
  function render() {
    const key = metric.value;
    const highest = Math.max(...rows.map(row => row[key]));
    bars.replaceChildren();
    groups.forEach(group => {
      const selected = rows.filter(row => row.set_key === group);
      const section = document.createElement("section"); section.className = "noise-group";
      const heading = document.createElement("h3"); heading.textContent = selected[0].label; section.append(heading);
      const dimensions = document.createElement("p"); dimensions.className = "small";
      dimensions.textContent = `${selected[0].n_features} original features → ${selected[0].n_inputs} model inputs`; section.append(dimensions);
      const chart = document.createElement("div"); chart.className = "bar-chart";
      chart.setAttribute("role", "group"); chart.setAttribute("aria-label", `${selected[0].label} ${names[key]}`);
      const chance = ["test_accuracy", "roc_auc"].includes(key);
      chart.classList.toggle("no-chance-baseline", !chance);
      const axis = document.createElement("div"); axis.className = "chart-axis"; axis.setAttribute("aria-hidden", "true");
      ["0", chance ? "0.50 chance" : "0.50", "1.00"].forEach(label => { const span = document.createElement("span"); span.textContent = label; axis.append(span); });
      chart.append(axis);
      selected.forEach(row => {
        const item = document.createElement("div"); item.className = "bar-row" + (row[key] === highest ? " best" : "");
        const label = document.createElement("div"); label.className = "bar-label"; label.textContent = row.classifier;
        const track = document.createElement("div"); track.className = "bar-track"; track.setAttribute("aria-hidden", "true");
        const fill = document.createElement("span"); fill.className = "bar-fill"; fill.style.setProperty("--bar-value", `${row[key] * 100}%`); track.append(fill);
        const value = document.createElement("strong"); value.className = "bar-value";
        value.textContent = key === "test_accuracy" ? row.accuracy_display : row[key].toFixed(3);
        item.append(label, track, value); chart.append(item);
        if (key === "test_accuracy") {
          const interval = document.createElement("p"); interval.className = "small";
          interval.textContent = `95% Wilson interval: ${row.ci_display}`;
          chart.append(interval);
        }
      });
      section.append(chart); bars.append(section);
    });
    status.textContent = `Three representations, two classifiers · ${names[key]} on the same test images. ${key === "test_accuracy" ? "Stored 95% Wilson intervals accompany accuracy." : "All values use a 0–1 scale; confidence intervals are available for accuracy only."}`;
  }
  metric.disabled = false; metric.addEventListener("change", render); render();
})();

(() => {
  const root = document.querySelector("[data-improvement-chart]");
  if (!root) return;
  const split = root.querySelector("#improvement-split");
  const metric = root.querySelector("#improvement-metric");
  const bars = root.querySelector("[data-improvement-bars]");
  const status = root.querySelector(".chart-status");
  const names = { test_accuracy: "test accuracy", roc_auc: "ROC AUC", f1: "F1 score", precision: "precision", recall: "recall" };
  let rows;
  try {
    rows = JSON.parse(document.getElementById("improvement-chart-data").textContent);
    if (!Array.isArray(rows) || rows.length !== 8 || rows.some(row => Object.keys(names).some(key => !Number.isFinite(row[key]) || row[key] < 0 || row[key] > 1))) throw new Error("Invalid improvement data");
  } catch (_) {
    status.textContent = "Interactive improvement data is unavailable. Use the static chart, exact table, or experiment CSV below.";
    return;
  }
  function render() {
    const selected = rows.filter(row => row.split === split.value);
    if (selected.length !== 4) return;
    const key = metric.value;
    const highest = Math.max(...selected.map(row => row[key]));
    const chance = ["test_accuracy", "roc_auc"].includes(key);
    const chart = document.createElement("div");
    chart.className = "bar-chart";
    chart.classList.toggle("no-chance-baseline", !chance);
    chart.setAttribute("role", "group");
    chart.setAttribute("aria-label", `${names[key]} for the improved fusion stages`);
    const axis = document.createElement("div"); axis.className = "chart-axis"; axis.setAttribute("aria-hidden", "true");
    ["0", chance ? "0.50 chance" : "0.50", "1.00"].forEach(label => { const span = document.createElement("span"); span.textContent = label; axis.append(span); });
    chart.append(axis);
    selected.forEach(row => {
      const item = document.createElement("div"); item.className = "bar-row" + (row[key] === highest ? " best" : "");
      const label = document.createElement("div"); label.className = "bar-label"; label.textContent = row.model_label; item.append(label);
      const track = document.createElement("div"); track.className = "bar-track"; track.setAttribute("aria-hidden", "true");
      const fill = document.createElement("span"); fill.className = "bar-fill"; fill.style.setProperty("--bar-value", `${row[key] * 100}%`); track.append(fill); item.append(track);
      const value = document.createElement("strong"); value.className = "bar-value"; value.textContent = key === "test_accuracy" ? row.accuracy_display : row[key].toFixed(3); item.append(value);
      chart.append(item);
      if (key === "test_accuracy") { const interval = document.createElement("p"); interval.className = "small"; interval.textContent = `95% Wilson interval: ${row.ci_display}`; chart.append(interval); }
    });
    bars.replaceChildren(chart);
    const baseline = selected.find(row => row.model === "published_baseline");
    const best = selected.find(row => row[key] === highest);
    status.textContent = `${selected[0].split_label} · ${names[key]} · ${baseline.model_label}: ${key === "test_accuracy" ? baseline.accuracy_display : baseline[key].toFixed(3)}; best: ${best.model_label}: ${key === "test_accuracy" ? best.accuracy_display : best[key].toFixed(3)}.`;
  }
  split.disabled = false; metric.disabled = false;
  split.addEventListener("change", render); metric.addEventListener("change", render); render();
})();