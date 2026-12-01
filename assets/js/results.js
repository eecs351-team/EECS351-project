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
