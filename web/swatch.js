// The fabric of a product, cut from its photo.
// H&M photographs each piece flat on a light grey backdrop. A square from the middle of
// the garment carries its print, weave or denim wash. Dividing it by a blurred copy of
// itself takes out the studio shading, leaving only the pattern, which the mannequin's
// clothes then wear at roughly real scale.
import * as THREE from "three";

const SIZE = 256;           // texture size in pixels
const cache = new Map();

export function swatch(variantId) {
  if (!variantId) return Promise.resolve(null);
  if (!cache.has(variantId)) cache.set(variantId, make(variantId).catch(() => null));
  return cache.get(variantId);
}

async function make(id) {
  const img = new Image();
  img.src = `img/${id}.webp`;
  await img.decode();
  const W = Math.min(600, img.width), H = Math.round((img.height / img.width) * W);
  const cv = document.createElement("canvas");
  cv.width = W; cv.height = H;
  const cx = cv.getContext("2d", { willReadFrequently: true });
  cx.drawImage(img, 0, 0, W, H);
  const px = cx.getImageData(0, 0, W, H).data;

  // the garment: pixels unlike the backdrop (the top rows are always backdrop)
  const bg = [0, 1, 2].map((c) => median(Array.from({ length: W * 4 }, (_, i) => px[i * 4 + c])));
  const mask = new Uint8Array(W * H);
  let x0 = W, x1 = 0, sx = 0, sy = 0, n = 0;
  for (let i = 0; i < W * H; i++) {
    const d = Math.abs(px[i * 4] - bg[0]) + Math.abs(px[i * 4 + 1] - bg[1]) + Math.abs(px[i * 4 + 2] - bg[2]);
    if (d <= 40) continue;
    mask[i] = 1; n++;
    const x = i % W, y = (i / W) | 0;
    sx += x; sy += y; x0 = Math.min(x0, x); x1 = Math.max(x1, x);
  }
  if (n < 500) return null;
  const width = x1 - x0 + 1, gx = sx / n, gy = sy / n;

  // a square that looks like most of the garment: its colour and its amount of fine
  // detail are both close to the garment's typical values. Buttons, labels, pockets and
  // the inside of a neckline are all unusual, so they're left out; a print stays a print
  const E = new Float32Array(W * H);
  for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
    const i = y * W + x, l = (j) => px[j * 4] + px[j * 4 + 1] + px[j * 4 + 2];
    E[i] = Math.min(255, Math.abs(l(i + 1) - l(i - 1)) + Math.abs(l(i + W) - l(i - W)));
  }
  const integral = (f) => {
    const I = new Float64Array((W + 1) * (H + 1));
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++)
      I[(y + 1) * (W + 1) + x + 1] = f(y * W + x) + I[y * (W + 1) + x + 1] + I[(y + 1) * (W + 1) + x] - I[y * (W + 1) + x];
    return (x, y, s) => I[(y + s) * (W + 1) + x + s] - I[y * (W + 1) + x + s] - I[(y + s) * (W + 1) + x] + I[y * (W + 1) + x];
  };
  const inside = integral((i) => mask[i]), detail = integral((i) => E[i]);
  const chan = [0, 1, 2].map((c) => integral((i) => px[i * 4 + c]));
  const typical = [0, 1, 2].map((c) => { const v = []; for (let i = 0; i < W * H; i += 7) if (mask[i]) v.push(px[i * 4 + c]); return median(v); });
  // pixels far from the garment's usual colour: a button, a logo, a seam's shadow
  const odd = integral((i) => (Math.abs(px[i * 4] - typical[0]) + Math.abs(px[i * 4 + 1] - typical[1]) + Math.abs(px[i * 4 + 2] - typical[2]) > 110 ? 1 : 0));
  let best = null;
  for (let s = Math.round(width * 0.22); s >= 32 && !best; s -= 8) {
    const cand = [];
    for (let y = 0; y + s <= H; y += 4) for (let x = 0; x + s <= W; x += 4) {
      if (inside(x, y, s) < s * s * 0.99) continue;
      const a = s * s;
      cand.push({ x, y, s, d: detail(x, y, s) / a, o: odd(x, y, s) / a, c: chan.map((f) => f(x, y, s) / a) });
    }
    if (!cand.length) continue;
    const dMed = median(cand.map((k) => k.d)) + 1, oMed = median(cand.map((k) => k.o)) + 0.002;
    let bs = Infinity;
    for (const k of cand) {
      const colour = Math.hypot(k.c[0] - typical[0], k.c[1] - typical[1], k.c[2] - typical[2]) / 60;
      const texture = Math.abs(Math.log((k.d + 1) / dMed));
      const away = Math.hypot(k.x + s / 2 - (gx + width * 0.1), k.y + s / 2 - gy) / width;
      const outliers = Math.abs(Math.log((k.o + 0.002) / oMed));
      const score = colour + texture + outliers + away * 0.3;
      if (score < bs) { bs = score; best = k; }
    }
  }
  if (!best) return null;

  // pattern only: each pixel over the local average, stored around mid-grey
  const { x, y, s } = best;
  const out = document.createElement("canvas");
  out.width = out.height = SIZE;
  const oc = out.getContext("2d", { willReadFrequently: true });
  oc.filter = "blur(0.7px)"; // photo grain and compression noise aren't the fabric
  oc.drawImage(cv, x, y, s, s, 0, 0, SIZE, SIZE);
  oc.filter = "none";
  const blurred = document.createElement("canvas");
  blurred.width = blurred.height = SIZE;
  const bc = blurred.getContext("2d", { willReadFrequently: true });
  bc.filter = `blur(${SIZE / 6}px)`;
  // draw mirrored copies around it so the blur doesn't darken the edges
  for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) {
    bc.save();
    bc.translate(SIZE / 2 + i * SIZE, SIZE / 2 + j * SIZE);
    bc.scale(i ? -1 : 1, j ? -1 : 1);
    bc.drawImage(out, -SIZE / 2, -SIZE / 2);
    bc.restore();
  }
  const a = oc.getImageData(0, 0, SIZE, SIZE), b = bc.getImageData(0, 0, SIZE, SIZE).data;
  const ratio = new Float32Array(SIZE * SIZE * 3);
  let contrast = 0;
  for (let i = 0, k = 0; i < a.data.length; i += 4) for (let c = 0; c < 3; c++, k++) {
    ratio[k] = (a.data[i + c] + 2) / (b[i + c] + 2);
    contrast += Math.abs(ratio[k] - 1);
  }
  contrast /= ratio.length;
  // a plain fabric keeps only a hint of its weave; a print keeps all of its pattern
  const keep = contrast < 0.05 ? 0.35 : contrast < 0.1 ? 0.7 : 1;
  for (let i = 0, k = 0; i < a.data.length; i += 4) for (let c = 0; c < 3; c++, k++)
    a.data[i + c] = Math.max(0, Math.min(255, Math.round((1 + (ratio[k] - 1) * keep) * 128)));
  oc.putImageData(a, 0, 0);
  const tex = new THREE.CanvasTexture(out);
  tex.wrapS = tex.wrapT = THREE.MirroredRepeatWrapping;
  tex.colorSpace = THREE.NoColorSpace;
  tex.anisotropy = 4;
  // metres of fabric the square covers: a flat-laid garment is about 0.6 m across
  return { tex, metres: (s / width) * 0.6, contrast };
}

function median(a) { a.sort((p, q) => p - q); return a[a.length >> 1]; }

// Wear a swatch on a material with no UVs: sample it along the three axes and blend by
// the surface direction (triplanar mapping), in the garment's own space
export function applySwatch(mat, sw) {
  mat.userData.swatch = sw;
  const prev = mat.onBeforeCompile;
  mat.onBeforeCompile = (sh, r) => {
    prev?.(sh, r);
    if (!sw) return;
    sh.uniforms.uSwatch = { value: sw.tex };
    sh.uniforms.uSwatchScale = { value: 1 / sw.metres };
    sh.vertexShader = sh.vertexShader
      .replace("#include <common>", "#include <common>\nvarying vec3 vTriPos;\nvarying vec3 vTriNrm;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvTriPos = position;\nvTriNrm = normal;");
    sh.fragmentShader = sh.fragmentShader
      .replace("#include <common>", "#include <common>\nvarying vec3 vTriPos;\nvarying vec3 vTriNrm;\nuniform sampler2D uSwatch;\nuniform float uSwatchScale;")
      .replace("#include <map_fragment>", `#include <map_fragment>
  {
    vec3 wt = pow(abs(normalize(vTriNrm)), vec3(4.0));
    wt /= wt.x + wt.y + wt.z;
    vec3 q = vTriPos * uSwatchScale + vec3(0.37, 0.21, 0.29); // keeps the mirror lines off the centre front
    vec3 t = texture2D(uSwatch, q.zy).rgb * wt.x + texture2D(uSwatch, q.xz).rgb * wt.y + texture2D(uSwatch, q.xy).rgb * wt.z;
    diffuseColor.rgb *= pow(t * 2.0, vec3(2.2));
  }`);
  };
  mat.customProgramCacheKey = () => (sw ? "swatch" : "plain");
}
