import {
  modes, palette, overview, gpu, memory, token, moe, mtp, kernels, quant,
  gpuTabs, memoryTabs, tokenTabs, moeTabs, kernelTabs, quantTabs,
} from "./scenes.js";

const scenes = {overview, gpu, memory, token, moe, mtp, kernels, quant};
const tabs = {gpu: gpuTabs, memory: memoryTabs, token: tokenTabs, moe: moeTabs, kernels: kernelTabs, quant: quantTabs};
const $ = (id) => document.getElementById(id);
const svg = $("diagram");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const narrow = matchMedia("(max-width: 680px)");
const settings = {
  tab: "", dss: 0, eu: 0, layer: 0, accept: "One rejection", scalar: "−2.5",
  int8: -13, iqIndex: 3, iqSigns: 1, iqScale: 2, dpA: "3,-2,5,1", dpB: "4,7,-3,2", dpAcc: 10,
};
const camera = {zoom: 1, x: 0, y: 0};
const defaultView = {w: 780, h: 445};
const cadence = 1850;
let mode = "overview", scene, current = 0, elapsed = 0, playing = false;
let lastTime = null, animation = 0;
let links = [], packets = [];

function escape(value) {
  return String(value)
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;").replaceAll("'", "&#39;");
}

function color(tone) { return palette[tone] || "#9da4bb"; }
function attrs(action, label) {
  if (!action) return "";
  return ` data-action="${escape(JSON.stringify(action))}" role="button" tabindex="0" aria-label="${escape(label)}"`;
}

function center(node) { return [node.x + node.w / 2, node.y + node.h / 2]; }
function port(node, toward) {
  const [x, y] = center(node);
  const dx = toward[0] - x, dy = toward[1] - y;
  if (Math.abs(dx) > Math.abs(dy)) return [x + Math.sign(dx) * node.w / 2, y];
  return [x, y + Math.sign(dy) * node.h / 2];
}

function lineGeometry(link, nodes) {
  const a = nodes.get(link.from), b = nodes.get(link.to);
  const p = link.via || [];
  const start = port(a, p[0] || center(b));
  const end = port(b, p.at(-1) || center(a));
  const points = [start, ...p, end];
  const routed = [start];
  for (const [x, y] of points.slice(1)) {
    const [px, py] = routed.at(-1);
    if (x !== px && y !== py) routed.push([x, py]);
    if (x !== px || y !== py) routed.push([x, y]);
  }
  return {d: routed.map((point, i) => `${i ? "L" : "M"}${point.join(" ")}`).join(" "), start, end};
}

function label(x, y, value, size, tone, anchor = "start", weight = 500, mono = true) {
  return `<text x="${x}" y="${y}" fill="${tone}" text-anchor="${anchor}" font-size="${size}" font-weight="${weight}"${mono ? ' font-family="var(--mono)"' : ""}>${escape(value)}</text>`;
}

function nodeMarkup(node, step) {
  const {id, x, y, w, h, tone, glyph, top, small} = node;
  const active = step.active.includes(id);
  const base = color(tone);
  const action = node.action || (node.step !== undefined ? ["step", node.step] : node.jump ? ["mode", ...node.jump] :
    scene.steps.some(item => item.active.includes(id)) ? ["node", id] : null);
  const titleY = top ? y + 22 : y + h / 2 + (node.meta ? -2 : 4);
  const titleX = x + (glyph ? 39 : 12);
  const lengthLimit = (w - (glyph ? 48 : 23)) / (small ? 6.1 : 7);
  const titleSize = Math.min(small ? 12 : 14, Math.max(10, (small ? 12 : 14) * lengthLimit / node.label.length));
  const metaSize = Math.min(10, (w - (glyph ? 49 : 24)) / Math.max(1, node.meta.length * .60));
  return `<g${attrs(action, node.label)} data-node="${escape(id)}" class="svg-node">
    <title>${escape(`${node.label}${node.meta ? ` — ${node.meta}` : ""}`)}</title>
    <rect class="focus-ring" x="${x}" y="${y}" width="${w}" height="${h}" rx="7"
      fill="${tone === "disabled" ? "url(#disabled)" : active ? "#232432" : "#191c27"}" stroke="${base}" stroke-opacity="${active ? .95 : .36}" stroke-width="${active ? 1.5 : 1}"/>
    ${active ? `<path d="M${x + 8} ${y}h${Math.min(w - 16, 42)}" fill="none" stroke="${base}" stroke-width="2"/>` : ""}
    ${glyph ? `<rect x="${x + 10}" y="${titleY - 13}" width="21" height="21" rx="4" fill="${base}" fill-opacity=".14"/>${label(x + 20.5, titleY + 2, glyph, 12, base, "middle", 700)}` : ""}
    ${label(titleX, titleY, node.label, titleSize, "#edf0fa", "start", 700, false)}
    ${node.meta ? label(titleX, titleY + 16, node.meta, metaSize, active ? "#d5daec" : "#9da4bb") : ""}
    ${node.jump ? label(x + w - 8, y + 13, "↗", 10, base, "end") : ""}
  </g>`;
}

function markMarkup(mark, step) {
  if (mark.type === "text") return label(mark.x, mark.y, mark.value, mark.size, color(mark.tone), mark.anchor, 600);
  if (mark.type === "frame") return `<rect x="${mark.x}" y="${mark.y}" width="${mark.w}" height="${mark.h}" rx="10"
    fill="#11141e" fill-opacity=".46" stroke="${color(mark.tone)}" stroke-opacity=".25" stroke-dasharray="5 5"/>`;
  const {x, y, w, h} = mark;
  let tone = mark.tone;
  let active = mark.selected || (mark.group && step.active.includes(mark.group));
  let value = mark.value;
  if (mark.expert !== undefined) {
    const inA = scene.experts.a.includes(mark.expert);
    const inB = scene.experts.b.includes(mark.expert);
    active = current === 3 ? inB : current > 0 && inA;
    tone = active ? current === 3 && inA ? "output" : "compute" : current === 3 && inA ? "memory" : "disabled";
  }
  if (mark.result && current >= 2) tone = mark.result;
  if (mark.showFrom !== undefined && current < mark.showFrom) value = "·";
  if (mark.reveal && current >= mark.reveal[0]) value = mark.reveal[1];
  if (mark.k !== undefined) active = mark.k === current - 1;
  if (mark.partials) {
    value = current > 0 ? mark.partials[Math.min(mark.partials.length - 1, current - 1)] : "–";
    active = current > 0;
  }
  const fill = color(tone);
  const accessible = mark.expert !== undefined ? `Inspect example expert ${mark.expert}` :
    mark.action?.[0] === "block" ? `Model block ${value}` :
    mark.action?.[0] === "eu" ? `DSS ${mark.action[1]}, EU ${mark.action[2]}${mark.inactive ? ", disabled" : ""}` : value;
  return `<g${attrs(mark.action, accessible)}${mark.expert !== undefined ? ` data-expert="${mark.expert}" data-active="${!!active}"` : ""}>
    ${mark.action || mark.expert !== undefined ? `<title>${escape(mark.action ? accessible : `Expert ${mark.expert}: inactive in this example`)}</title>` : ""}
    <rect class="focus-ring" x="${x}" y="${y}" width="${w}" height="${h}" rx="${h < 20 ? 2 : 4}"
      fill="${mark.inactive ? "url(#disabled)" : fill}" fill-opacity="${mark.inactive ? 1 : active ? .42 : .11}"
      stroke="${fill}" stroke-opacity="${active ? .95 : .38}"/>
    ${value !== "" ? label(x + w / 2, y + h / 2 + (mark.tiny || h < 20 ? 2.5 : 3.5),
      value, mark.tiny || h < 20 ? 8 : 11, mark.inactive ? "#99a1b5" : "#e8e9f4", "middle", 660) : ""}
  </g>`;
}

function renderDiagram() {
  const focus = svg.contains(document.activeElement) ? document.activeElement.dataset.action : null;
  const step = scene.steps[current];
  const nodes = new Map(scene.nodes.map(node => [node.id, node]));
  const activeLinks = new Set(step.flow.map(pair => pair.join(":")));
  links = scene.links.map(link => ({...link, ...lineGeometry(link, nodes), active: activeLinks.has(`${link.from}:${link.to}`)}));
  const view = scene.view || defaultView;
  svg.setAttribute("viewBox", `0 0 ${view.w} ${view.h}`);
  svg.classList.toggle("compact", !!scene.view);
  svg.setAttribute("aria-label", `${scene.title}. ${step.title}.`);
  svg.innerHTML = `<defs>
    <pattern id="disabled" width="6" height="6" patternUnits="userSpaceOnUse"><rect width="6" height="6" fill="#1c1e28"/><path d="M-1 1l2-2M0 6l6-6m-1 7 2-2" stroke="#61677a" stroke-opacity=".5"/></pattern>
    ${Object.entries(palette).map(([tone, fill]) => `<marker id="arrow-${tone}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="m1 1 6 3-6 3" fill="none" stroke="${fill}" stroke-width="1.15"/></marker>`).join("")}
  </defs><g id="world">
    ${scene.marks.filter(mark => mark.type !== "cell").map(mark => markMarkup(mark, step)).join("")}
    ${links.map((link, i) => `<path id="wire${i}" d="${link.d}" fill="none" stroke="${color(link.tone)}"
      stroke-opacity="${link.active ? .88 : .38}" stroke-width="${link.active ? 1.9 : 1.2}"
      stroke-linejoin="round" marker-end="url(#arrow-${link.tone})"/>
      ${link.label ? label((link.start[0] + link.end[0]) / 2 + (link.start[0] === link.end[0] ? 8 : 0), (link.start[1] + link.end[1]) / 2 - 6, link.label, 9, "#a7aec4") : ""}`).join("")}
    ${scene.nodes.map(node => nodeMarkup(node, step)).join("")}
    ${scene.marks.filter(mark => mark.type === "cell").map(mark => markMarkup(mark, step)).join("")}
    ${links.map((link, i) => link.active ? `<g id="packet${i}" aria-hidden="true" pointer-events="none">
        <circle r="6" fill="${color(link.tone)}" opacity=".2"/><rect x="-3" y="-3" width="6" height="6" rx="1" fill="${color(link.tone)}"/>
      </g>` : "").join("")}
  </g>`;
  packets = links.flatMap((link, i) => {
    if (!link.active) return [];
    const path = $(`wire${i}`);
    return [{path, length: path.getTotalLength(), packet: $(`packet${i}`)}];
  });
  updateCamera();
  positionPackets();
  if (focus) [...svg.querySelectorAll("[data-action]")].find(el => el.dataset.action === focus)?.focus();
}

function positionPackets() {
  const progress = reducedMotion.matches ? .5 : Math.max(.04, Math.min(.96, elapsed / cadence));
  for (const [i, {path, length, packet}] of packets.entries()) {
    const p = path.getPointAtLength(length * (i % 2 ? progress * .84 + .08 : progress));
    packet.setAttribute("transform", `translate(${p.x} ${p.y})`);
  }
}

function updateCamera() {
  $("world").setAttribute("transform", `translate(${camera.x} ${camera.y}) scale(${camera.zoom})`);
  $("zoom-fit").textContent = `${Math.round(camera.zoom * 100)}%`;
}

function fit() { Object.assign(camera, {zoom: 1, x: 0, y: 0}); updateCamera(); }
function zoom(factor, point = {x: (scene.view || defaultView).w / 2, y: (scene.view || defaultView).h / 2}) {
  const next = Math.max(.55, Math.min(5, camera.zoom * factor));
  const ratio = next / camera.zoom;
  camera.x = point.x - ratio * (point.x - camera.x);
  camera.y = point.y - ratio * (point.y - camera.y);
  camera.zoom = next;
  updateCamera();
}

function fillInspector() {
  const step = scene.steps[current];
  const tone = color(step.tone);
  const jump = step.jump ? (step.jump[0] === mode && step.jump[1] === "Pipeline" ? "Back to pipeline" :
    `Explore ${step.jump[1] || modes.find(item => item.id === step.jump[0]).title}`) : "";
  $("explanation").innerHTML = `<span class="phase" style="--tone:${tone}">STEP ${String(current + 1).padStart(2, "0")} · ${escape(step.name.toUpperCase())}</span>
    <h2>${escape(step.title)}</h2><p>${escape(step.description)}</p>
    ${step.formula ? `<code class="formula">${escape(step.formula)}</code>` : ""}
    ${jump ? `<button type="button" class="jump" id="jump">${escape(jump)} ↗</button>` : ""}`;
  $("jump")?.addEventListener("click", () => open(...step.jump));
  $("facts").innerHTML = scene.facts.map(([key, value]) => `<div><dt>${escape(key)}</dt><dd>${escape(value)}</dd></div>`).join("");
  $("sources").innerHTML = scene.sources.map(([name, url]) =>
    `<li>${url ? `<a href="${escape(url)}" target="_blank" rel="noopener noreferrer">${escape(name)} ↗</a>` : escape(name)}</li>`).join("");
}

function renderParameters() {
  const container = $("parameters");
  container.hidden = !scene.controls?.length;
  container.innerHTML = (scene.controls || []).map(control => {
    const value = settings[control.key];
    const properties = `data-setting="${control.key}" aria-label="${escape(control.label)}"`;
    const field = control.values ? `<select ${properties}>${control.values.map(option =>
      `<option${value === option ? " selected" : ""}>${escape(option)}</option>`).join("")}</select>` :
      `<input ${properties} ${control.wide ? 'class="wide" maxlength="24"' :
        `type="number" min="${control.min}" max="${control.max}" step="1"`} value="${escape(value)}">`;
    return `<label>${escape(control.label)} ${field}</label>`;
  }).join("");
}

function renderTimeline() {
  $("timeline").innerHTML = scene.steps.map((step, i) =>
    `<li><button type="button" data-step="${i}" title="${escape(step.title)}">${escape(step.name)}</button></li>`).join("");
}

function renderStep() {
  renderDiagram();
  fillInspector();
  updateTransport();
}

function updateTransport() {
  const timeline = $("timeline");
  const buttons = timeline.querySelectorAll("button");
  buttons.forEach((button, i) => {
    button.classList.toggle("done", i < current);
    if (i === current) button.setAttribute("aria-current", "step");
    else button.removeAttribute("aria-current");
    button.setAttribute("aria-label", `Step ${i + 1}: ${scene.steps[i].name}`);
  });
  const active = buttons[current].getBoundingClientRect();
  const bounds = timeline.getBoundingClientRect();
  if (active.right > bounds.right) timeline.scrollLeft += active.right - bounds.right;
  if (active.left < bounds.left) timeline.scrollLeft += active.left - bounds.left;
  $("step-counter").textContent = `${String(current + 1).padStart(2, "0")} / ${String(scene.steps.length).padStart(2, "0")}`;
  $("back").disabled = current === 0;
  $("forward").disabled = current === scene.steps.length - 1;
  $("play").innerHTML = playing ? '<span aria-hidden="true">Ⅱ</span> Pause' : '<span aria-hidden="true">▶</span> Play';
}

function showScene() {
  settings.compact = narrow.matches;
  scene = scenes[mode](settings);
  const selected = modes.find(item => item.id === mode);
  $("section-label").textContent = `ARCHITECTURE LAB / ${String(modes.indexOf(selected) + 1).padStart(2, "0")}`;
  $("title").textContent = selected.title;
  $("subtitle").textContent = selected.summary;
  $("mode-tag").textContent = selected.tag;
  $("diagram-title").textContent = scene.title;
  for (const button of $("navigation").querySelectorAll("button")) {
    if (button.dataset.mode === mode) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
  $("scene-tabs").innerHTML = (tabs[mode] || []).map(tab =>
    `<button type="button" data-tab="${escape(tab)}" aria-pressed="${tab === settings.tab}">${escape(tab)}</button>`).join("");
  renderParameters();
  renderTimeline();
  renderStep();
}

function open(nextMode, tab, updateUrl = true) {
  if (!Object.hasOwn(scenes, nextMode)) nextMode = "overview";
  const priorTab = settings.tab;
  const hadTabFocus = document.activeElement?.parentElement === $("scene-tabs");
  mode = nextMode;
  settings.tab = tabs[mode]?.includes(tab) ? tab : tabs[mode]?.[0] || "";
  if (updateUrl) {
    const hash = `#${mode}${settings.tab && settings.tab !== tabs[mode]?.[0] ? `/${encodeURIComponent(settings.tab)}` : ""}`;
    if (location.hash !== hash) history.pushState(null, "", hash);
  }
  pause();
  current = 0;
  elapsed = 0;
  Object.assign(camera, {zoom: 1, x: 0, y: 0});
  showScene();
  if (hadTabFocus && priorTab !== settings.tab) $("scene-tabs").querySelector('[aria-pressed="true"]')?.focus();
}

function fromHash() {
  const [name, tab] = location.hash.slice(1).split("/");
  let decoded;
  try { decoded = decodeURIComponent(tab || ""); } catch { decoded = ""; }
  open(name || "overview", decoded, false);
}

function pause() {
  playing = false;
  cancelAnimationFrame(animation);
  lastTime = null;
}

function setStep(index) {
  pause();
  current = Math.min(scene.steps.length - 1, Math.max(0, index));
  elapsed = 0;
  renderStep();
}

function tick(time) {
  if (!playing) return;
  if (lastTime !== null) elapsed += Math.min(time - lastTime, 100) * Number($("speed").value);
  lastTime = time;
  if (elapsed >= cadence) {
    if (current === scene.steps.length - 1) {
      elapsed = cadence;
      positionPackets();
      pause();
      updateTransport();
      return;
    }
    current++;
    elapsed -= cadence;
    renderStep();
  }
  positionPackets();
  animation = requestAnimationFrame(tick);
}

function togglePlayback() {
  if (playing) pause();
  else {
    if (elapsed >= cadence) setStep(0);
    playing = true;
    animation = requestAnimationFrame(tick);
  }
  updateTransport();
}

function act(action) {
  const [type, a, b] = action;
  if (type === "step") setStep(a);
  if (type === "mode") open(a, b);
  if (type === "dss" || type === "eu") {
    settings.dss = a;
    settings.eu = b ?? 0;
    open("gpu", type === "dss" ? "Dual subslice" : "Execution unit");
  }
  if (type === "block") {
    settings.layer = a;
    open("moe", settings.tab);
    svg.querySelector(`[aria-label="Model block ${a}"]`)?.focus();
  }
  if (type === "expert") {
    setStep(current === 3 ? 3 : 1);
    const cell = svg.querySelector(`[data-expert="${a}"]`);
    const status = cell.dataset.active === "true" ? "selected" : "not selected";
    const detail = document.createElement("p");
    detail.textContent = `Expert ${a} is ${status} in the highlighted example route.`;
    $("explanation").append(detail);
  }
  if (type === "node") {
    const matches = scene.steps.flatMap((step, i) => step.active.includes(a) ? [i] : []);
    setStep(matches.find(i => i > current) ?? matches[0]);
  }
}

$("navigation").innerHTML = modes.map(item => `<button type="button" data-mode="${item.id}"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="${item.icon}"/></svg>${item.title}</button>`).join("");
$("navigation").addEventListener("click", event => {
  const button = event.target.closest("[data-mode]");
  if (button) open(button.dataset.mode);
});
$("scene-tabs").addEventListener("click", event => {
  const button = event.target.closest("[data-tab]");
  if (button) open(mode, button.dataset.tab);
});
$("timeline").addEventListener("click", event => {
  const target = event.target.closest("[data-step]");
  if (target) setStep(Number(target.dataset.step));
});
$("parameters").addEventListener("change", event => {
  const field = event.target;
  const control = scene.controls.find(item => item.key === field.dataset.setting);
  if (!control) return;
  let value = field.value;
  if (field.type === "number") value = Math.min(control.max, Math.max(control.min, Math.trunc(Number(value) || 0)));
  settings[control.key] = value;
  field.value = value;
  pause();
  elapsed = 0;
  scene = scenes[mode](settings);
  renderStep();
});
window.addEventListener("hashchange", fromHash);
$("play").addEventListener("click", togglePlayback);
$("reset").addEventListener("click", () => { setStep(0); fit(); });
$("back").addEventListener("click", () => setStep(current - 1));
$("forward").addEventListener("click", () => setStep(current + 1));
$("zoom-in").addEventListener("click", () => zoom(1.25));
$("zoom-out").addEventListener("click", () => zoom(.8));
$("zoom-fit").addEventListener("click", fit);

function svgPoint(event) {
  return new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
}

let drag = null;
const touches = new Map();
let pinch = null;
let suppressClick = false;
function pinchGeometry() {
  const [a, b] = touches.values();
  return {x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, span: Math.hypot(a.x - b.x, a.y - b.y)};
}
svg.addEventListener("wheel", event => {
  event.preventDefault();
  zoom(event.deltaY > 0 ? .89 : 1.12, svgPoint(event));
}, {passive: false});
svg.addEventListener("pointerdown", event => {
  if (event.pointerType === "touch") {
    touches.set(event.pointerId, svgPoint(event));
    if (touches.size === 2) {
      for (const id of touches.keys()) svg.setPointerCapture(id);
      pinch = pinchGeometry();
      drag = null;
      suppressClick = true;
      return;
    }
  }
  if (!event.isPrimary || event.button !== 0) return;
  suppressClick = false;
  drag = {id: event.pointerId, origin: svgPoint(event), x: camera.x, y: camera.y};
});
svg.addEventListener("pointermove", event => {
  if (touches.has(event.pointerId)) touches.set(event.pointerId, svgPoint(event));
  if (pinch && touches.size >= 2) {
    const next = pinchGeometry();
    zoom(next.span / Math.max(1, pinch.span), pinch);
    camera.x += next.x - pinch.x;
    camera.y += next.y - pinch.y;
    updateCamera();
    pinch = next;
    return;
  }
  if (drag?.id !== event.pointerId) return;
  const cursor = svgPoint(event);
  const dx = cursor.x - drag.origin.x, dy = cursor.y - drag.origin.y;
  if (!suppressClick && Math.hypot(dx, dy) < 5) return;
  if (!suppressClick) svg.setPointerCapture(event.pointerId);
  suppressClick = true;
  svg.classList.add("dragging");
  camera.x = drag.x + dx;
  camera.y = drag.y + dy;
  updateCamera();
});
for (const name of ["pointerup", "pointercancel", "lostpointercapture", "pointerleave"]) {
  svg.addEventListener(name, event => {
    if (name !== "pointerleave" || !svg.hasPointerCapture(event.pointerId)) touches.delete(event.pointerId);
    if (touches.size < 2) pinch = null;
    if (drag?.id !== event.pointerId || (name === "pointerleave" && suppressClick)) return;
    drag = null;
    svg.classList.remove("dragging");
  });
}
svg.addEventListener("click", event => {
  if (suppressClick) return;
  const target = event.target.closest("[data-action]");
  if (target) act(JSON.parse(target.dataset.action));
});
document.addEventListener("keydown", event => {
  const svgAction = svg.contains(event.target) && event.target.closest("[data-action]");
  if (svgAction && event.key === "Escape") {
    $("zoom-fit").focus();
    return;
  }
  if (svgAction && (event.key === "Enter" || event.key === " ")) {
    event.preventDefault();
    act(JSON.parse(svgAction.dataset.action));
    return;
  }
  if (event.target.closest("button, input, select, a, summary") || event.altKey || event.ctrlKey || event.metaKey) return;
  const actions = {" ": togglePlayback, ArrowLeft: () => setStep(current - 1), ArrowRight: () => setStep(current + 1),
    "+": () => zoom(1.25), "-": () => zoom(.8)};
  if (actions[event.key]) { event.preventDefault(); actions[event.key](); }
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden && playing) { pause(); updateTransport(); }
});
reducedMotion.addEventListener("change", positionPackets);
narrow.addEventListener("change", () => {
  Object.assign(camera, {zoom: 1, x: 0, y: 0});
  showScene();
});
fromHash();
