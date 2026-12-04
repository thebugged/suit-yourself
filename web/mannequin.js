// The realistic mannequin: MakeHuman's CC0 body mesh, morphed to the measurements
// the body model predicts, wearing MakeHuman clothing assets fitted to the same mesh.
// The mesh, its morphs and the clothes are built by src/build_body.py.
import * as THREE from "three";

// how much each measurement counts when fitting, and how reluctant each morph is to move
const FIT_WEIGHT = {
  Chest: 1, Waist: 1, Hips: 1, Thigh: 0.6, "Upper arm": 0.5, Neck: 0.4, "Shoulder width": 0.5,
  "Inside leg": 1, "Arm length": 0.5, "Shoulder height": 0.4, "Waist height": 0.4,
};
const PENALTY = { weight: 0.5, muscle: 1.2, belly: 6, waist: 1.5, hips: 1.5, bust: 1.5, thigh: 1.5 };
const RANGE = { weight: [-1, 1.8], muscle: [-1, 1], belly: [0, 2] };

let mesh = null;

export const HANGING = new Set(["mini", "pencil", "midi", "maxi", "shift", "flapper", "halter_midi"]);
export const lowerMask = () => mesh.lower;
export const bodyIndex = () => mesh.index;
export const bodyCount = () => mesh.nBody;

export async function loadMannequin() {
  if (mesh) return mesh;
  const [man, bin, garments] = await Promise.all([
    fetch("data/mannequin.json").then((r) => r.json()),
    fetch("data/mannequin.bin").then((r) => r.arrayBuffer()),
    fetch("data/garments/index.json").then((r) => r.json()),
  ]);
  const view = (d) => new { float32: Float32Array, int16: Int16Array, uint16: Uint16Array, uint8: Uint8Array }[d.type](bin, d.offset, d.length);
  mesh = { n: man.vertices, nBody: man.body_vertices, index: view(man.index), lower: view(man.lower), frames: {}, garments, loaded: new Map() };
  for (const [name, f] of Object.entries(man.frames)) {
    mesh.frames[name] = { position: view(f.position), deltas: view(f.deltas), scale: f.delta_scale, morphs: f.morphs, m0: f.m0, J: f.J };
  }
  return mesh;
}

// small dense solve for the fit (about 14 unknowns)
function solve(A, b) {
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = c + 1; r < n; r++) {
      const k = M[r][c] / M[c][c];
      for (let j = c; j <= n; j++) M[r][j] -= k * M[c][j];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let j = r + 1; j < n; j++) s -= M[r][j] * x[j];
    x[r] = s / M[r][r];
  }
  return x;
}

// find morph weights and an overall scale that reproduce the target measurements (cm)
export function fit(frame, target) {
  const F = mesh.frames[frame];
  const names = F.morphs.filter((n) => n !== "height");
  const keys = Object.keys(FIT_WEIGHT);
  const J = keys.map((k) => names.map((n) => F.J[k][n]));
  const js = names.map((n) => F.J.stature[n]);
  let w = names.map(() => 0), s = 1;
  for (let it = 0; it < 4; it++) {
    s = target.Height / (F.m0.stature + js.reduce((a, v, i) => a + v * w[i], 0));
    const r = keys.map((k) => target[k] / s - F.m0[k]);
    const A = names.map((_, i) => names.map((_, j) => keys.reduce((a, k, q) => a + FIT_WEIGHT[k] * J[q][i] * J[q][j], 0) + (i === j ? PENALTY[names[i]] ?? 4 : 0)));
    const b = names.map((_, i) => keys.reduce((a, k, q) => a + FIT_WEIGHT[k] * J[q][i] * r[q], 0));
    w = solve(A, b).map((v, i) => { const [lo, hi] = RANGE[names[i]] ?? [-2, 2]; return Math.min(hi, Math.max(lo, v)); });
  }
  s = target.Height / (F.m0.stature + js.reduce((a, v, i) => a + v * w[i], 0));
  return { s, weights: Object.fromEntries(names.map((n, i) => [n, w[i]])) };
}

// vertex positions in metres, standing on y = 0 (the helpers clothes bind to come along)
export function shape(frame, { s, weights }) {
  const F = mesh.frames[frame], n = mesh.n, out = new Float32Array(n * 3);
  out.set(F.position);
  F.morphs.forEach((name, k) => {
    const w = weights[name];
    if (!w) return;
    const d = F.deltas, base = k * n * 3, f = w * F.scale;
    for (let i = 0; i < n * 3; i++) out[i] += d[base + i] * f;
  });
  let floor = Infinity;
  for (let i = 1; i < mesh.nBody * 3; i += 3) floor = Math.min(floor, out[i]);
  const m = 0.1 * s; // decimetres to metres, then the fitted scale
  for (let i = 0; i < out.length; i += 3) {
    out[i] *= m; out[i + 1] = (out[i + 1] - floor) * m; out[i + 2] *= m;
  }
  return out;
}

export function bodyGeometry(pos, hidden = null) {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  const idx = mesh.index;
  if (!hidden) g.setIndex(new THREE.BufferAttribute(idx, 1));
  else {
    // drop the body under the clothes, so skin never pokes through
    const keep = [];
    for (let t = 0; t < idx.length; t += 3) {
      if (hidden[idx[t]] || hidden[idx[t + 1]] || hidden[idx[t + 2]]) continue;
      keep.push(idx[t], idx[t + 1], idx[t + 2]);
    }
    g.setIndex(keep);
  }
  g.computeVertexNormals();
  return g;
}

// ---------- clothes ----------
// which MakeHuman garment stands in for an H&M product
export function template(item) {
  const men = item.frame === "Men", t = item.type, len = item.length, sl = item.sleeve;
  switch (item.shape) {
    case "top":
      if (t === "Polo shirt") return "polo";
      if (sl === "none" || t === "Vest top") return men ? "tee_m" : "tank";
      if (sl === "long" || sl === "three_quarter") return men ? "sweater_m" : "longtop";
      return men ? "tee_m" : "tee_f";
    case "shirt": return men || t === "Shirt" ? "shirt" : "blouse";
    case "knit":
      if (t === "Cardigan") return "cardigan";
      return men ? "sweater_m" : "sweater";
    case "outer": return ["knee", "calf", "ankle"].includes(len) || t === "Coat" ? "cardigan" : "shirt";
    case "trousers":
      if (t === "Leggings/Tights" || item.fit === "tight") return men ? "jeans_m" : "skinny";
      if (item.fit === "loose") return men ? "jeans_m" : "wide";
      if (men) return /denim|jeans/i.test(item.desc || "") ? "jeans_m" : "trousers_m";
      return "trousers_f";
    case "shorts": return "shorts";
    case "skirt": return { thigh: "mini", calf: "midi", ankle: "maxi" }[len] ?? "pencil";
    case "dress":
      if (sl === "short" || sl === "long" || sl === "three_quarter") return "flapper";
      if (len === "calf" || len === "ankle") return "halter_midi";
      return "shift";
  }
  return men ? "tee_m" : "tee_f";
}

export async function loadGarment(key) {
  if (mesh.loaded.has(key)) return mesh.loaded.get(key);
  const info = mesh.garments[key];
  const buf = await fetch(`data/garments/${key}.bin`).then((r) => r.arrayBuffer());
  let o = 0;
  const take = (Type, len) => { const a = new Type(buf, o, len); o += len * Type.BYTES_PER_ELEMENT; return a; };
  const weights = take(Float32Array, info.n * 3);
  const offsets = take(Float32Array, info.n * 3);
  const faces = take(info.n < 65536 ? Uint16Array : Uint32Array, info.faces);
  const refs = take(Uint16Array, info.n * 3);
  const del = take(Uint16Array, info.delete);
  const g = { ...info, refs, weights, offsets, faces, del };
  mesh.loaded.set(key, g);
  return g;
}

// MakeHuman's proxy fitting: each garment vertex is a weighted point on a body
// triangle plus an offset scaled to the body's size
export function garmentGeometry(g, pos, push = 0) {
  const S = [1, 1, 1];
  g.scale.forEach((sc, k) => {
    if (!sc) return;
    const [a, b, s1, s2] = sc;
    S[k] = s1 === 0 ? Math.abs(pos[a * 3 + k] - pos[b * 3 + k]) / s2 : (pos[b * 3 + k] - pos[a * 3 + k]) / (s2 - s1);
  });
  const p = new Float32Array(g.n * 3);
  for (let i = 0; i < g.n; i++) {
    for (let k = 0; k < 3; k++) {
      p[i * 3 + k] = pos[g.refs[i * 3] * 3 + k] * g.weights[i * 3] + pos[g.refs[i * 3 + 1] * 3 + k] * g.weights[i * 3 + 1]
        + pos[g.refs[i * 3 + 2] * 3 + k] * g.weights[i * 3 + 2] + g.offsets[i * 3 + k] * S[k];
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(p, 3));
  geo.setIndex(new THREE.BufferAttribute(g.faces, 1));
  geo.computeVertexNormals();
  if (push) {
    // outer layers sit a little further out, so they cover what's underneath
    const nrm = geo.getAttribute("normal").array;
    for (let i = 0; i < p.length; i++) p[i] += nrm[i] * push;
    geo.computeVertexNormals();
  }
  return geo;
}
