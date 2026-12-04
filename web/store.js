// Data loading, saved state, the rail's ranking and the outfit rules, shared by every page.
import { Search } from "./search.js";
import { loadMannequin } from "./mannequin.js";

export const $ = (id) => document.getElementById(id);
// bump IMG_VERSION whenever the photos are regenerated, so browsers don't reuse old copies
const IMG_VERSION = 1;
export const img = (id) => `img/${id}.webp?v=${IMG_VERSION}`;

export const SHAPES = [
  ["All", null], ["Tops", ["top", "shirt"]], ["Knitwear", ["knit"]], ["Outerwear", ["outer"]],
  ["Trousers", ["trousers"]], ["Shorts", ["shorts"]], ["Skirts", ["skirt"]], ["Dresses", ["dress"]],
];
const SLOT = { top: "top", shirt: "top", knit: "top", trousers: "bottom", shorts: "bottom", skirt: "bottom", dress: "dress", outer: "outer" };
export const SLIDER_LABELS = {
  Shoulders: ["Narrower", "Broader"], Waist: ["Slimmer", "Fuller"], Hips: ["Narrower", "Wider"], Legs: ["Shorter", "Longer"],
};

export const data = { model: null, items: [], byId: new Map(), search: null };

// ---------- saved state (localStorage, every access guarded) ----------
const KEY = "suit-yourself-v1";
export const state = { frame: "Women", height: null, weight: null, sliders: {}, outfit: {}, history: [] };
export function loadState() {
  try {
    const s = JSON.parse(localStorage.getItem(KEY) || "null");
    if (s) Object.assign(state, s);
  } catch { /* storage blocked: start fresh */ }
}
export function saveState() {
  try { localStorage.setItem(KEY, JSON.stringify(state)); } catch { /* private mode: state lasts this page only */ }
}

export async function loadData() {
  const [model, cat] = await Promise.all([
    fetch("data/body.json").then((r) => r.json()),
    fetch("data/catalogue.json").then((r) => r.json()),
    loadMannequin(),
  ]);
  data.model = model;
  data.items = cat.items.map((it) => ({ ...it, v: Float32Array.from(it.v) }));
  data.byId = new Map(data.items.map((it) => [it.id, it]));
  data.search = new Search(data.items, cat.slang, cat.frame_words);
  // drop anything saved that is no longer in the catalogue
  for (const [slot, w] of Object.entries(state.outfit)) if (!data.byId.has(w.id)) delete state.outfit[slot];
  state.history = state.history.filter((id) => data.byId.has(id));
  const f = model.frames[state.frame];
  if (!f) state.frame = "Women";
  if (state.height == null) resetBody(state.frame);
}

export function resetBody(frame) {
  const f = data.model.frames[frame];
  state.frame = frame;
  state.height = f.height[2];
  state.weight = f.weight[2];
  state.sliders = {};
}

// ---------- outfit ----------
// photo colours read darker than the cloth because of studio shading, so lift them a little
export function cloth(hex) {
  const n = parseInt(hex.slice(1), 16), c = [n >> 16, (n >> 8) & 255, n & 255].map((v) => v / 255);
  const lift = c.map((v) => Math.min(1, v + (1 - v) * 0.12));
  return "#" + lift.map((v) => Math.round(v * 255).toString(16).padStart(2, "0")).join("");
}

export function wearing() {
  return Object.values(state.outfit).map((w) => {
    const item = data.byId.get(w.id);
    const variant = item.variants.find((v) => v.id === w.variant) || item.variants[0];
    return { item, variant, colour: cloth(variant.hex) };
  });
}

export function isWorn(id) {
  return Object.values(state.outfit).some((w) => w.id === id);
}

export function wear(item, variantId = item.variants[0].id) {
  const slot = SLOT[item.shape];
  if (slot === "dress") { delete state.outfit.top; delete state.outfit.bottom; }
  if (slot === "top" || slot === "bottom") delete state.outfit.dress;
  state.outfit[slot] = { id: item.id, variant: variantId };
  state.history = state.history.filter((h) => h !== item.id).concat(item.id).slice(-20);
  saveState();
}

export function takeOff(id) {
  for (const [slot, w] of Object.entries(state.outfit)) if (w.id === id) delete state.outfit[slot];
  saveState();
}

export function defaultOutfit(frame) {
  const best = (shape) => data.items.filter((i) => i.frame === frame && i.shape === shape).sort((a, b) => b.sales - a.sales)[0];
  state.outfit = {};
  const top = best("top"), bottom = best("trousers");
  if (top) state.outfit.top = { id: top.id, variant: top.variants[0].id };
  if (bottom) state.outfit.bottom = { id: bottom.id, variant: bottom.variants[0].id };
}

// ---------- ranking: Ariadne's idea, with try-ons as the history ----------
const TEMP = 0.05, POP_WEIGHT = 0.5, HALF_LIFE = 4; // half-life counted in try-ons
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

function taste() {
  const h = state.history.filter((id) => data.byId.get(id).frame === state.frame);
  if (!h.length) return null;
  const dim = data.items[0].v.length, u = new Float32Array(dim);
  let total = 0;
  h.forEach((id, k) => {
    const w = Math.pow(0.5, (h.length - 1 - k) / HALF_LIFE), v = data.byId.get(id).v;
    total += w;
    for (let i = 0; i < dim; i++) u[i] += w * v[i];
  });
  const n = Math.hypot(...u) || 1;
  for (let i = 0; i < dim; i++) u[i] /= n;
  return { u, confidence: total / (total + 1), history: h };
}

export function rank(shapes = null) {
  const t = taste();
  return data.items
    .filter((it) => it.frame === state.frame && (!shapes || shapes.includes(it.shape)))
    .map((it) => {
      const tasteScore = t ? (t.confidence * dot(t.u, it.v)) / TEMP : 0;
      const trend = POP_WEIGHT * Math.log1p(it.sales);
      return { it, tasteScore, trend, score: tasteScore + trend };
    })
    .sort((a, b) => b.score - a.score);
}

export function reason(e) {
  const t = taste();
  if (!t || e.tasteScore < e.trend * 1.6) return "Best seller this month";
  let best = null, bestC = -Infinity;
  for (const id of t.history) {
    if (id === e.it.id) continue;
    const c = dot(data.byId.get(id).v, e.it.v);
    if (c > bestC) { bestC = c; best = data.byId.get(id); }
  }
  return best ? `Goes with the ${best.name.toLowerCase()}` : "Best seller this month";
}

export function toast(text) {
  let t = document.getElementById("toast");
  if (!t) {
    t = document.createElement("div");
    t.id = "toast";
    t.setAttribute("role", "status");
    document.body.append(t);
  }
  t.textContent = text;
  t.classList.add("show");
  clearTimeout(t._h);
  t._h = setTimeout(() => t.classList.remove("show"), 3200);
}
