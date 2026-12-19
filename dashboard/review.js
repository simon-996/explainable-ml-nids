"use strict";
const fields = ["Duration", "Forward packets", "Backward packets", "Forward bytes",
  "Backward bytes", "Byte rate", "Packet rate", "Mean forward packet size"];
const units = ["µs", "", "", "B", "B", "B/s", "pkt/s", "B"];
const categories = ["Duration", "Packet counts", "Byte totals", "Transfer rates", "Forward packet size"];
const groupOf = [0,1,1,2,2,3,3,4];
const el = id => document.getElementById(id);
const num = n => n.toLocaleString("en-US", {maximumFractionDigits: 2});
const pct = n => (100*n).toFixed(2) + "%";
const sign = n => n < 0 ? "down" : "up";
const points = n => (n < 0 ? "−" : n > 0 ? "+" : "") +
  (Math.abs(n) > 0 && Math.abs(n) < .00005 ? "<0.01" : (100*Math.abs(n)).toFixed(2)) + " pp";
let position = 0;
let mode = "C";

function evidence(c) {
  if (mode === "A") {
    el("evidence").innerHTML = '<h2>Prediction only</h2><p class="quiet">This view shows the measurements and detector output without a feature explanation.</p>';
    return;
  }
  const grouped = mode === "C";
  const groups = grouped ? c.groups : c.top.map(i => [i]);
  const values = groups.map(g => g.reduce((s, i) => s + c.weights[i], 0));
  // Keep bar lengths comparable when switching between views of this case.
  const groupMagnitudes = c.groups.map(g => Math.abs(g.reduce((s,i) => s+c.weights[i], 0)));
  const limit = Math.max(.00001, ...c.weights.map(Math.abs), ...groupMagnitudes);
  const rows = groups.map((g, i) => {
    const v = values[i];
    const label = grouped ? categories[groupOf[g[0]]] : fields[g[0]];
    const item = `<span class="label">${label}</span>
      <span class="bars" aria-hidden="true"><i class="${v < 0 ? "minus" : ""}" style="width:${Math.abs(v)*49/limit}%"></i></span>
      <span class="value ${sign(v)}">${points(v)}</span>`;
    if (!grouped) return `<div class="feature">${item}</div>`;
    const parts = g.map(j => `<div class="member"><span>${fields[j]}</span>
      <span class="${sign(c.weights[j])}">${points(c.weights[j])}</span></div>`).join("");
    return `<details><summary class="feature">${item}</summary>${parts}</details>`;
  }).join("");
  el("evidence").innerHTML = `<h2>${grouped ? "Grouped contributions" : "Top five contributions"}</h2>
    <p>${grouped ? "Open a group to see each feature’s contribution." : "Features ranked by absolute contribution to this score."}</p>
    <div class="reference"><span>Average background score</span><b>${pct(c.base)}</b></div>
    <div class="axis"><span class="down">− Lowers score</span><span class="up">+ Raises score</span></div>
    ${rows || "<p>No entries met the display rule.</p>"}
    <p class="note">Values in percentage points (pp). ${grouped ? "Groups are ranked by the magnitude of their mean contribution across ten fits." : "Three features are omitted, so the list may not sum to the score."}</p>`;
}

function render() {
  const c = REVIEW.cases[position];
  el("caseTitle").textContent = "Case " + String(position+1).padStart(2, "0");
  el("count").textContent = "of " + REVIEW.cases.length;
  el("prev").disabled = position === 0;
  el("next").disabled = position === REVIEW.cases.length - 1;
  el("verdict").textContent = c.score >= .5 ? "Attack" : "Normal";
  el("score").textContent = pct(c.score);
  el("fill").style.width = (c.score * 100) + "%";
  el("fields").innerHTML = fields.map((label,i) =>
    `<div class="row"><dt>${label}</dt><dd>${num(c.fields[i])} ${units[i]}</dd></div>`).join("");
  document.querySelectorAll("[data-mode]").forEach(b => b.setAttribute("aria-pressed", b.dataset.mode === mode));
  document.querySelectorAll("[data-answer]").forEach(b => b.setAttribute("aria-pressed","false"));
  el("message").textContent = "Practice only. Your choice is cleared when you switch views or cases.";
  evidence(c);
}
el("environment").textContent = REVIEW.synthetic ? "Synthetic demo" : "Local preview";
el("source").textContent = REVIEW.synthetic ?
  "These six artificial flows use a demonstration model trained on synthetic measurements." :
  "These are local validation cases for interface checks. Keep this file private.";
el("prev").onclick = () => { if (position > 0) { position--; render(); } };
el("next").onclick = () => { if (position+1 < REVIEW.cases.length) { position++; render(); } };
document.querySelectorAll("[data-mode]").forEach(b => b.onclick = () => {
  if (mode !== b.dataset.mode) { mode = b.dataset.mode; render(); }
});
document.querySelectorAll("[data-answer]").forEach(b => b.onclick = () => {
  const clear = b.getAttribute("aria-pressed") === "true";
  document.querySelectorAll("[data-answer]").forEach(other => other.setAttribute("aria-pressed", !clear && b===other));
  el("message").textContent = clear ? "Choice cleared." : b.dataset.answer + " selected for practice. Select again to clear.";
});
el("openHelp").onclick = () => el("guide").showModal();
el("closeHelp").onclick = () => el("guide").close();
render();
