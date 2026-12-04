import { createStage } from "./scene.js";
import { predict } from "./body.js";
import {
  $, img, data, state, SHAPES, SLIDER_LABELS, loadState, saveState, loadData, resetBody,
  wearing, wear, takeOff, isWorn, defaultOutfit, rank, reason, toast,
} from "./store.js";

const MEASURE_ROWS = ["Chest", "Waist", "Hips", "Shoulder width", "Inside leg", "Arm length"];
let stage, shapeFilter = null, query = "";

// ---------- body panel ----------
function setupBody() {
  document.querySelectorAll("[data-frame]").forEach((b) =>
    b.addEventListener("click", () => {
      if (b.dataset.frame === state.frame) return;
      resetBody(b.dataset.frame);
      defaultOutfit(state.frame);
      saveState();
      syncBodyInputs();
      update();
      renderRail();
    }));
  for (const k of ["height", "weight"]) {
    $(k).addEventListener("input", () => { state[k] = +$(k).value; saveState(); update(); });
  }
  $("sliders").innerHTML = Object.keys(data.model.sliders).map((k) => `
    <div class="field slider">
      <label for="s-${k}">${k}</label>
      <input type="range" id="s-${k}" min="-2" max="2" step="0.1" value="0" aria-describedby="s-${k}-ends">
      <div class="ends" id="s-${k}-ends"><span>${SLIDER_LABELS[k][0]}</span><span>${SLIDER_LABELS[k][1]}</span></div>
    </div>`).join("");
  for (const k of Object.keys(data.model.sliders)) {
    $(`s-${k}`).addEventListener("input", (e) => { state.sliders[k] = +e.target.value; saveState(); update(); });
  }
  $("reset").addEventListener("click", () => { state.sliders = {}; saveState(); syncBodyInputs(); update(); });
}

function syncBodyInputs() {
  const f = data.model.frames[state.frame];
  document.querySelectorAll("[data-frame]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.frame === state.frame));
  Object.assign($("height"), { min: f.height[0], max: f.height[1], value: state.height });
  Object.assign($("weight"), { min: f.weight[0], max: f.weight[1], value: state.weight });
  for (const k of Object.keys(data.model.sliders)) $(`s-${k}`).value = state.sliders[k] || 0;
  // the shape tabs depend on the frame (no skirts or dresses for the men's mannequin)
  renderShapes();
}

const ftIn = (cm) => { const i = Math.round(cm / 2.54); return `${Math.floor(i / 12)}′${i % 12}″`; };

function update() {
  const m = predict(data.model, state.frame, state.height, state.weight, state.sliders);
  $("height-out").textContent = `${state.height} cm (${ftIn(state.height)})`;
  $("weight-out").textContent = `${state.weight} kg (${Math.round(state.weight * 2.205)} lb)`;
  $("measures").innerHTML = MEASURE_ROWS.map((k) => `<div><dt>${k}</dt><dd>${Math.round(m[k])} cm</dd></div>`).join("");
  const bmi = state.weight / (state.height / 100) ** 2, [lo, hi] = data.model.frames[state.frame].bmi;
  $("warn").hidden = bmi >= lo && bmi <= hi;
  stage.render(state.frame, m, wearing());
  renderWearing();
}

// ---------- what's on ----------
function renderWearing() {
  const on = wearing();
  $("wearing").replaceChildren(...on.map(({ item, variant }) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.innerHTML = `<span class="sw" style="background:${variant.hex}"></span><span class="nm"></span><span aria-hidden="true">×</span>`;
    b.querySelector(".nm").textContent = item.name;
    b.setAttribute("aria-label", `Take off ${item.name}`);
    b.addEventListener("click", () => { takeOff(item.id); update(); renderRail(); });
    return b;
  }));
}

// ---------- rail ----------
function renderShapes() {
  const tabs = SHAPES.filter(([, s]) => !s || data.items.some((i) => i.frame === state.frame && s.includes(i.shape)));
  if (shapeFilter && !tabs.some(([, s]) => s && s.join() === shapeFilter.join())) shapeFilter = null;
  $("shapes").replaceChildren(...tabs.map(([label, s]) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = label;
    b.setAttribute("aria-pressed", String((s && shapeFilter && s.join() === shapeFilter.join()) || (!s && !shapeFilter)));
    b.addEventListener("click", () => { shapeFilter = s; renderShapes(); renderRail(); });
    return b;
  }));
}

function results() {
  let list = rank(shapeFilter);
  if (!query.trim()) {
    const h = state.history.filter((id) => data.byId.get(id).frame === state.frame).length;
    $("note").textContent = h ? `Ranked by what you've tried on` : `Best sellers first. Try something on and the rail adapts.`;
    return list;
  }
  const { words, shown, frame } = data.search.parse(query);
  const s = data.search.scores(words);
  const scoreOf = new Map(data.items.map((it, i) => [it.id, s[i]]));
  // keyword relevance first, the taste ranking breaks ties
  list = list.filter((e) => scoreOf.get(e.it.id) > 0)
    .map((e, i) => ({ ...e, rel: scoreOf.get(e.it.id) + 0.02 * (list.length - i) / list.length }))
    .sort((a, b) => b.rel - a.rel);
  const understood = shown.join(" ");
  const fixed = understood !== query.trim().toLowerCase().split(/\s+/).filter((w) => !(w in data.search.frameWords)).join(" ");
  let note = list.length ? `${list.length} result${list.length > 1 ? "s" : ""}` : "Nothing matches";
  if (fixed && understood) note += ` for “${understood}”`;
  if (frame && frame !== state.frame) note += `. Switch to the ${frame === "Men" ? "♂" : "♀"} body for ${frame === "Men" ? "menswear" : "womenswear"}`;
  $("note").textContent = note;
  return list;
}

function card(e) {
  const it = e.it, worn = isWorn(it.id);
  const li = document.createElement("li");
  li.className = "card" + (worn ? " worn" : "");
  li.innerHTML = `
    <div class="tile">
      <img alt="" loading="lazy" width="600" height="900">
      <span class="tag">Wearing</span>
      <button type="button" class="save"></button>
    </div>
    <div class="meta">
      <p class="name"></p>
      <div class="swatches" role="group"></div>
      <p class="why"></p>
    </div>`;
  const current = (state.outfit[Object.keys(state.outfit).find((k) => state.outfit[k].id === it.id)] || {}).variant;
  let variant = it.variants.find((v) => v.id === current) || it.variants[0];
  const im = li.querySelector("img");
  im.src = img(variant.id);
  im.alt = it.name;
  li.querySelector(".name").textContent = it.name;
  li.querySelector(".why").textContent = reason(e);
  const btn = li.querySelector(".save");
  btn.textContent = worn ? "Take off" : "Try on";
  btn.addEventListener("click", () => {
    if (isWorn(it.id)) { takeOff(it.id); } else { wear(it, variant.id); toast(`Wearing the ${it.name.toLowerCase()}. The rail now leans toward it.`); }
    update();
    renderRail();
  });
  im.addEventListener("click", () => btn.click());
  const sw = li.querySelector(".swatches");
  sw.setAttribute("aria-label", `Colours of ${it.name}`);
  it.variants.forEach((v) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "sw";
    b.style.background = v.hex;
    b.title = v.colour;
    b.setAttribute("aria-label", v.colour);
    b.setAttribute("aria-pressed", String(v.id === variant.id));
    b.addEventListener("click", () => {
      variant = v;
      im.src = img(v.id);
      sw.querySelectorAll(".sw").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      if (isWorn(it.id)) { wear(it, v.id); update(); }
    });
    sw.append(b);
  });
  return li;
}

const PAGE = 24;
let list = [], shown = 0, observer;
function renderRail() {
  list = results();
  shown = 0;
  $("rail").replaceChildren();
  more();
}
function more() {
  const next = list.slice(shown, shown + PAGE);
  $("rail").append(...next.map(card));
  shown += next.length;
  const sentinel = document.getElementById("more") || Object.assign(document.createElement("li"), { id: "more" });
  $("rail").append(sentinel);
  observer.disconnect();
  if (shown < list.length) observer.observe(sentinel);
}

// ---------- mobile: one panel at a time under the mannequin ----------
function setupTabs() {
  document.querySelectorAll("[data-tab]").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll("[data-tab]").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
    document.body.dataset.tab = b.dataset.tab;
  }));
  document.body.dataset.tab = "rail";
}

async function init() {
  loadState();
  await loadData();
  if (!Object.keys(state.outfit).length && !state.history.length) defaultOutfit(state.frame);
  stage = createStage($("stage"));
  stage.controls.addEventListener("start", () => $("tip").classList.add("gone"), { once: true });
  observer = new IntersectionObserver((es) => { if (es.some((x) => x.isIntersecting)) more(); }, { root: null, rootMargin: "600px" });
  setupBody();
  setupTabs();
  syncBodyInputs();
  update();
  let t;
  $("q").addEventListener("input", () => { clearTimeout(t); t = setTimeout(() => { query = $("q").value; renderRail(); }, 120); });
  renderRail();
}

init();
