// The 3D view: renderer, lights, camera controls, and the mannequin with its outfit.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { fit as fitBody, shape, bodyGeometry, template, loadGarment, garmentGeometry, HANGING, lowerMask } from "./mannequin.js";
import { topology, relax, hang, flatten, smooth } from "./cloth.js";
import { swatch, applySwatch } from "./swatch.js";

// garments are drawn innermost first, each layer a little further from the body
const LAYER = { trousers: 0, shorts: 0, skirt: 0.1, top: 0.5, shirt: 0.5, dress: 0.5, knit: 0.9, outer: 1.6 };

// the lowest point of a pair of trousers' centre seam, below the waistband
function crotchOf(p, top) {
  let crotch = Infinity;
  for (let i = 0; i < p.length; i += 3) if (Math.abs(p[i]) < 0.015 && p[i + 1] < top - 0.05) crotch = Math.min(crotch, p[i + 1]);
  return crotch;
}

// the fly: the front of the trousers between the crotch and a little below the waistband,
// weighted 1 in the middle and fading out at the edges
function flyPanel(geo) {
  const p = geo.getAttribute("position").array, n = p.length / 3;
  let top = -Infinity;
  for (let i = 1; i < p.length; i += 3) top = Math.max(top, p[i]);
  const crotch = crotchOf(p, top);
  if (!Number.isFinite(crotch)) return null;
  const y0 = crotch - 0.03, y1 = crotch + 0.13;
  let zMin = Infinity, zMax = -Infinity;
  for (let i = 0; i < n; i++) if (p[i * 3 + 1] > y0 && p[i * 3 + 1] < y1) { zMin = Math.min(zMin, p[i * 3 + 2]); zMax = Math.max(zMax, p[i * 3 + 2]); }
  const zMid = (zMin + zMax) / 2, w = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const x = Math.abs(p[i * 3]), y = p[i * 3 + 1], z = p[i * 3 + 2];
    if (z < zMid || y < y0 || y > y1) continue;
    const fx = Math.min(1, Math.max(0, (0.1 - x) / 0.04)), fy = Math.min(1, (y - y0) / 0.03, (y1 - y) / 0.03);
    w[i] = fx * Math.max(0, fy);
  }
  return w;
}

// which parts of a garment fall from their widest point, and how much they may narrow
// below it (share per metre). Tight things (leggings, skinny jeans) keep to the body.
function hangGroups(geo, item, key) {
  const shape = item?.shape;
  if (item?.fit === "tight" || key === "skinny") return [];
  const p = geo.getAttribute("position").array, n = p.length / 3;
  let top = -Infinity;
  for (let i = 1; i < p.length; i += 3) top = Math.max(top, p[i]);
  const pick = (f) => { const out = []; for (let i = 0; i < n; i++) if (f(p[i * 3], p[i * 3 + 1])) out.push(i); return Int32Array.from(out); };
  if (shape === "trousers" || shape === "shorts") {
    // each leg from just below the hips; wide legs don't narrow at all
    // how much narrower the hem is than the thigh: wide legs not at all, cigarette and
    // slim legs down to the calf
    const d = item?.desc || "";
    const taper = key === "wide" || item?.fit === "loose" || /wide|flare|palazzo|bootcut|culotte/i.test(d) ? 0
      : /taper|cigarette|slim|skinny|jogger|cuff/i.test(d) ? 1.4
      : /straight/i.test(d) ? 0.5 : 0.6;
    // the legs start at the crotch
    const crotch = crotchOf(p, top);
    const below = Number.isFinite(crotch) ? crotch - 0.03 : top - 0.25;
    return [pick((x, y) => x > 0 && y < below), pick((x, y) => x < 0 && y < below)].map((verts) => ({ verts, taper }));
  }
  if (shape === "skirt") return [{ verts: pick(() => true), taper: key === "pencil" ? 0.5 : 0 }];
  if (shape === "dress") return [{ verts: pick(() => true), taper: key === "shift" ? 0.25 : 0.1, arc: 0.9, fullBelow: top - 0.45 }];
  // tops: straight down from the bust and shoulder blades, front and back only (sleeves are at the sides)
  return [{ verts: pick(() => true), taper: shape === "outer" ? 0.15 : 0.25, arc: 0.95 }];
}

// The colour of a product photo is the cloth as lit in a bright studio, so it reads lighter
// than the cloth would under the fitting room's lights; it's taken as it is here, and the
// lights are set so a garment facing the camera shows about the photo's colour
function fabricColour(hex) {
  return new THREE.Color(hex);
}

// The front V of an open jacket, from the collar down to the top button, found from the
// jacket's own shape. Returns a test for "is vertex v inside it (widened by margin)"
function vOpening(geo) {
  const p = geo.getAttribute("position").array;
  let top = -Infinity, bottom = Infinity;
  for (let i = 1; i < p.length; i += 3) { top = Math.max(top, p[i]); bottom = Math.min(bottom, p[i]); }
  const neck = top - 0.02, button = top - (top - bottom) * 0.55;
  // the middle of the torso, front to back, at chest height
  let zMin = Infinity, zMax = -Infinity;
  for (let i = 0; i < p.length; i += 3) if (Math.abs(p[i]) < 0.1 && Math.abs(p[i + 1] - (top - 0.2)) < 0.03) { zMin = Math.min(zMin, p[i + 2]); zMax = Math.max(zMax, p[i + 2]); }
  const zMid = (zMin + zMax) / 2;
  const half = (y) => 0.085 * Math.min(1, Math.max(0, (y - button) / (neck - button))) + 0.004;
  const test = (q, v, margin) => {
    const x = q[v * 3], y = q[v * 3 + 1], z = q[v * 3 + 2];
    if (z < zMid || y < button - margin || y > top + 0.05) return false;
    return Math.abs(x) < half(y) + margin;
  };
  test.half = half;
  // on the front, at the height of the V, where its edge should run
  test.near = (q, v) => q[v * 3 + 2] > zMid && q[v * 3 + 1] > button && q[v * 3 + 1] < top + 0.05;
  return test;
}

// ?glued in the address shows the clothes as MakeHuman binds them, with no cloth passes
const GLUED = new URLSearchParams(location.search).has("glued");


export function createStage(el, { autoRotate = false, interactive = true, frameHeight = null, zoom = true } = {}) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  el.append(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(26, 1, 0.1, 50);
  camera.position.set(1.0, 1.1, 3.7);

  // a soft studio around the figure, so folds and the sheen of fabric show
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
  scene.add(new THREE.HemisphereLight(0xffffff, 0xd9d4cc, 0.8));
  const key = new THREE.DirectionalLight(0xffffff, 1.9);
  key.position.set(2.2, 4, 3);
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  Object.assign(key.shadow.camera, { left: -1.2, right: 1.2, top: 2.4, bottom: -0.2, near: 0.5, far: 10 });
  key.shadow.radius = 6;
  scene.add(key);
  const rim = new THREE.DirectionalLight(0xfff3e0, 0.9);
  rim.position.set(-3, 2.5, -2.5);
  scene.add(rim);

  // a low round plinth, like a shop display, and a soft shadow on it
  const plinth = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.44, 0.04, 64),
    new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.9 }));
  plinth.position.y = -0.02;
  plinth.receiveShadow = true;
  scene.add(plinth);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enablePan = false;
  controls.enableDamping = true;
  controls.minPolarAngle = Math.PI * 0.3;
  controls.maxPolarAngle = Math.PI * 0.56;
  controls.autoRotate = autoRotate && !matchMedia("(prefers-reduced-motion: reduce)").matches;
  controls.autoRotateSpeed = 1.2;
  controls.enabled = interactive;
  if (!interactive || !zoom) controls.enableZoom = false;

  // a matte, slightly warm finish, like a display mannequin
  const skin = new THREE.MeshStandardMaterial({ color: 0xe9e3dc, roughness: 0.6, metalness: 0, envMapIntensity: 0.4 });
  let figure = null, F = null;

  function clear(obj) {
    obj.traverse((o) => { if (o.geometry) o.geometry.dispose(); if (o.material && o.material !== skin) o.material.dispose(); });
    scene.remove(obj);
  }

  let token = 0;
  async function render(frameName, measurements, outfit) {
    const my = ++token;
    const sorted = [...outfit].sort((a, b) => (LAYER[a.item?.shape] ?? 0) - (LAYER[b.item?.shape] ?? 0));
    const [loaded, swatches] = await Promise.all([
      Promise.all(sorted.map(({ item, key }) => loadGarment(key || template(item)))),
      Promise.all(sorted.map(({ variant }) => swatch(variant?.id))),
    ]);
    if (my !== token) return; // a newer render started while the clothes were loading
    const body = shape(frameName, fitBody(frameName, measurements));
    const hidden = new Uint8Array(body.length / 3);
    for (const g of loaded) for (const v of g.del) hidden[v] = 1;
    const keys = sorted.map(({ item, key }) => key || template(item));
    // each layer sits a little further out than the one under it; outerwear more so
    const geos = loaded.map((g, i) => garmentGeometry(g, body, i * 0.005 + (i > 0 && sorted[i].item?.shape === "outer" ? 0.01 : 0)));
    // let each garment fall from its widest point, then span the hollows it was glued into
    const fly = [];
    if (!GLUED) geos.forEach((geo, i) => {
      const topo = topology(loaded[i]);
      hang(geo, hangGroups(geo, sorted[i].item, keys[i]), topo);
      relax(geo, topo);
      if (["trousers", "shorts"].includes(sorted[i].item?.shape)) {
        fly[i] = flyPanel(geo);
        if (fly[i]) flatten(geo, topo, fly[i]);
      }
      smooth(geo, topo, 4);
    });
    const minY = (geo) => { const p = geo.getAttribute("position").array; let m = Infinity; for (let i = 1; i < p.length; i += 3) m = Math.min(m, p[i]); return m; };
    // skirts and dresses: the legs under them are hidden, so they can't poke through the fabric
    keys.forEach((k, i) => {
      if (!HANGING.has(k)) return;
      const hem = minY(geos[i]) + 0.09, lower = lowerMask();
      for (let v = 0; v < lower.length; v++) if (lower[v] && body[v * 3 + 1] > hem) hidden[v] = 1;
    });
    // a top worn over trousers or a skirt: tuck the waistband under the top's hem
    sorted.forEach(({ item }, i) => {
      if (!["trousers", "shorts", "skirt"].includes(item?.shape)) return;
      sorted.forEach(({ item: over }, j) => {
        if (j <= i || !["top", "shirt", "knit", "outer"].includes(over?.shape)) return;
        if (keys[j] === "cardigan" && !GLUED) return; // open at the front, so it doesn't hide the waistband
        // the part of the waistband above the top's hem is hidden anyway, so drop it.
        // Hems aren't level (a shirt tail hangs lower at the back), so the hem height is
        // found separately in each direction around the body
        const B = 32, q = geos[j].getAttribute("position").array, hemAt = new Float32Array(B).fill(Infinity);
        const bin = (x, z) => Math.floor(((Math.atan2(x, z) + Math.PI) / (2 * Math.PI)) * B) % B;
        for (let v = 0; v < q.length; v += 3) {
          if (q[v + 1] < 0.5 || Math.abs(q[v]) > 0.25) continue; // torso only, not the sleeves
          const b = bin(q[v], q[v + 2]);
          hemAt[b] = Math.min(hemAt[b], q[v + 1]);
        }
        const p = geos[i].getAttribute("position").array, idx = geos[i].index.array, keep = [];
        // flare the top's lower edge out over the waistband, the way an untucked top sits
        let waistTop = -Infinity;
        for (let v = 0; v < p.length; v += 3) if (Math.abs(p[v]) < 0.25) waistTop = Math.max(waistTop, p[v + 1]);
        const qn = geos[j].getAttribute("normal").array;
        for (let v = 0; v < q.length; v += 3) {
          if (Math.abs(q[v]) > 0.25) continue;
          const d = waistTop + 0.04 - q[v + 1];
          if (d <= 0) continue;
          const push = 0.018 * Math.min(1, d / 0.04);
          for (let k = 0; k < 3; k++) q[v + k] += qn[v + k] * push;
        }
        geos[j].getAttribute("position").needsUpdate = true;
        geos[j].computeVertexNormals();
        const above = (v) => p[v * 3 + 1] > hemAt[bin(p[v * 3], p[v * 3 + 2])] + 0.02;
        for (let t = 0; t < idx.length; t += 3) {
          if (above(idx[t]) && above(idx[t + 1]) && above(idx[t + 2])) continue;
          keep.push(idx[t], idx[t + 1], idx[t + 2]);
        }
        geos[i].setIndex(keep);
      });
    });
    // a closed jacket (drawn with the button-up template) hides the top under it completely;
    // drawing both only lets the inner one show through at the armpits
    const UPPER = ["top", "shirt", "knit"];
    const closedOuter = sorted.some(({ item }, i) => item?.shape === "outer" && keys[i] === "shirt");
    const skip = sorted.map(({ item }) => closedOuter && UPPER.includes(item?.shape));
    // a jacket drawn with the button-up template is worn open at the neck, like a blazer:
    // cut a V down its front and show the top under it only through that V
    const jacket = sorted.findIndex(({ item }, i) => item?.shape === "outer" && keys[i] === "shirt");
    if (jacket >= 0 && !GLUED && sorted.some(({ item }) => UPPER.includes(item?.shape))) {
      const inV = vOpening(geos[jacket]);
      const cut = (geo, keepInside, margin) => {
        const p = geo.getAttribute("position").array, idx = geo.index.array, keep = [];
        for (let t = 0; t < idx.length; t += 3) {
          const any = [0, 1, 2].some((k) => inV(p, idx[t + k], margin));
          if (any === keepInside) keep.push(idx[t], idx[t + 1], idx[t + 2]);
        }
        geo.setIndex(keep);
      };
      cut(geos[jacket], false, 0);
      // straighten the cut: the jacket's new edge sits on the line of the V, not on
      // whichever triangles happened to be left
      const p = geos[jacket].getAttribute("position").array, idx = geos[jacket].index.array;
      const used = new Uint8Array(p.length / 3);
      for (const v of idx) used[v] = 1;
      for (let v = 0; v < used.length; v++) {
        if (!used[v] || !inV.near(p, v)) continue;
        const half = inV.half(p[v * 3 + 1]);
        if (Math.abs(p[v * 3]) < half + 0.02) p[v * 3] = Math.sign(p[v * 3] || 1) * half;
      }
      geos[jacket].getAttribute("position").needsUpdate = true;
      geos[jacket].computeVertexNormals();
      sorted.forEach(({ item }, i) => {
        if (!UPPER.includes(item?.shape)) return;
        cut(geos[i], true, 0.03);
        skip[i] = false;
      });
    }
    if (figure) clear(figure);
    figure = new THREE.Group();
    figure.add(new THREE.Mesh(bodyGeometry(body, loaded.length ? hidden : null), skin));
    sorted.forEach(({ item, variant, colour }, i) => {
      // matte fabric in the product's own colour, wearing the pattern from its photo
      const mat = new THREE.MeshStandardMaterial({
        color: fabricColour(variant?.hex || colour), roughness: 0.9, side: THREE.DoubleSide, envMapIntensity: 0.25,
        polygonOffset: true, polygonOffsetFactor: -1 - i, polygonOffsetUnits: -1 - i,
      });
      // light whichever side of the cloth faces the camera: a few garments have triangles
      // wound the other way, which otherwise show up as black patches
      mat.onBeforeCompile = (sh) => {
        sh.fragmentShader = sh.fragmentShader.replace("#include <normal_fragment_begin>",
          "#include <normal_fragment_begin>\n  if (dot(normal, normalize(vViewPosition)) < 0.0) normal = -normal;");
      };
      if (!GLUED) applySwatch(mat, swatches[i]);
      if (!skip[i]) figure.add(new THREE.Mesh(geos[i], mat));
    });
    figure.traverse((o) => { if (o.isMesh) o.castShadow = true; });
    scene.add(figure);
    F = true;
    heightM = frameHeight || measurements.Height / 100;
    fit();
  }

  // move the camera so the whole figure fits, whatever the canvas shape
  let heightM = 1.7, fitted = false;
  function fit() {
    const t = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    const dist = Math.max((heightM * 0.66) / t, (heightM * 0.4) / (t * camera.aspect));
    controls.target.set(0, heightM * 0.5, 0);
    controls.minDistance = dist * 0.45;
    controls.maxDistance = dist * 1.4;
    if (!fitted) {
      const dir = new THREE.Vector3(0.26, 0.08, 1).normalize();
      camera.position.copy(controls.target).addScaledVector(dir, dist);
      fitted = true;
    } else {
      const off = camera.position.clone().sub(controls.target);
      const len = THREE.MathUtils.clamp(off.length(), controls.minDistance, controls.maxDistance);
      camera.position.copy(controls.target).addScaledVector(off.normalize(), len);
    }
    controls.update();
  }

  function resize() {
    const w = el.clientWidth, h = el.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    // keep the whole body in frame on narrow screens
    camera.fov = w / h < 0.75 ? 32 : 26;
    camera.updateProjectionMatrix();
    fitted = false;
    if (F) fit();
  }
  new ResizeObserver(resize).observe(el);
  resize();

  renderer.setAnimationLoop(() => {
    controls.update();
    renderer.render(scene, camera);
  });

  return { render, renderKeys: render, controls, camera };
}
