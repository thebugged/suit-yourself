// Making MakeHuman clothes sit like cloth.
// MakeHuman clothes are glued to the body triangle by triangle, so on their own they
// follow every dip (between the breasts, the small of the back, between the legs) like
// paint. The passes here reshape a garment once for each body, with no animation:
//  0. hang()    lets it fall from its widest point (bust, hips, thigh) instead of
//               following the body back in below it
//  1. relax()   spans the hollows the way stretched fabric does; it never moves inward
//  2. flatten() lays a stiff panel (the fly of a pair of trousers) flat
//  3. smooth()  irons out small dents and creases without shrinking the garment

// ---------- topology, worked out once per garment ----------
export function topology(g) {
  if (g.topo) return g.topo;
  const n = g.n, f = g.faces;
  const seen = new Map(); // edge -> the third vertex of the first triangle that has it
  const edges = [], bends = [];
  for (let t = 0; t < f.length; t += 3) {
    for (let e = 0; e < 3; e++) {
      const a = f[t + e], b = f[t + ((e + 1) % 3)], c = f[t + ((e + 2) % 3)];
      const lo = Math.min(a, b), hi = Math.max(a, b), k = lo * n + hi;
      const o = seen.get(k);
      if (o === undefined) { seen.set(k, c); edges.push(lo, hi); }
      else if (o >= 0) { if (o !== c) bends.push(o, c); seen.set(k, -1); } // the two tips of a hinge
    }
  }
  const start = new Uint32Array(n + 1);
  for (let i = 0; i < edges.length; i++) start[edges[i] + 1]++;
  for (let i = 0; i < n; i++) start[i + 1] += start[i];
  const adj = new Uint32Array(start[n]), fill = start.slice(0, n);
  for (let i = 0; i < edges.length; i += 2) {
    adj[fill[edges[i]]++] = edges[i + 1];
    adj[fill[edges[i + 1]]++] = edges[i];
  }
  g.topo = { edges: Uint32Array.from(edges), bends: Uint32Array.from(bends), start, adj };
  return g.topo;
}

// ---------- 1. span the hollows ----------
// outward-only smoothing: each vertex moves along its normal toward the average of its
// neighbours, but only when that average lies outside it (a dip), never inward
export function relax(geo, { start, adj }, iterations = 24) {
  const p = geo.getAttribute("position").array, n = p.length / 3;
  geo.computeVertexNormals();
  const nrm = geo.getAttribute("normal").array.slice(), step = new Float32Array(n);
  for (let it = 0; it < iterations; it++) {
    for (let i = 0; i < n; i++) {
      const s = start[i], e = start[i + 1];
      step[i] = 0;
      if (e === s) continue;
      let x = 0, y = 0, z = 0;
      for (let j = s; j < e; j++) { const q = adj[j] * 3; x += p[q]; y += p[q + 1]; z += p[q + 2]; }
      const k = 1 / (e - s), i3 = i * 3;
      const dn = (x * k - p[i3]) * nrm[i3] + (y * k - p[i3 + 1]) * nrm[i3 + 1] + (z * k - p[i3 + 2]) * nrm[i3 + 2];
      if (dn > 0) step[i] = 0.5 * dn;
    }
    for (let i = 0; i < n; i++) {
      if (!step[i]) continue;
      const i3 = i * 3;
      p[i3] += step[i] * nrm[i3]; p[i3 + 1] += step[i] * nrm[i3 + 1]; p[i3 + 2] += step[i] * nrm[i3 + 2];
    }
  }
  geo.computeVertexNormals();
}

// ---------- 0. fall from the widest point ----------
// Fabric doesn't follow the body back in below its widest point: a T-shirt falls straight
// from the bust, a trouser leg from the thigh, a skirt from the hips. For each group of
// vertices (one per leg, or the whole torso), work down from the top in slices, and in
// each direction around the body let the garment narrow by at most `taper` per metre.
// `arc` limits it to the front and back (in radians from straight ahead), which keeps
// sleeves at the sides out of it; below `fullBelow` it applies all the way round.
export function hang(geo, groups, topo = null) {
  const p = geo.getAttribute("position").array;
  // the push is collected first, so it can be smoothed over the mesh before it's applied:
  // worked out in slices and directions, it would otherwise leave steps in the cloth
  const push = new Float32Array(p.length);
  const SLICE = 0.02, B = 32;
  for (const { verts, taper, arc = Math.PI, fullBelow = -Infinity } of groups) {
    if (verts.length < 20) continue;
    // the group's axis: a straight line through the centres of its slices
    let y0 = Infinity, y1 = -Infinity;
    for (const v of verts) { y0 = Math.min(y0, p[v * 3 + 1]); y1 = Math.max(y1, p[v * 3 + 1]); }
    const S = Math.floor((y1 - y0) / SLICE) + 1;
    const sx = new Float64Array(S), sz = new Float64Array(S), sn = new Float64Array(S);
    for (const v of verts) { const s = Math.floor((y1 - p[v * 3 + 1]) / SLICE); sx[s] += p[v * 3]; sz[s] += p[v * 3 + 2]; sn[s]++; }
    let n = 0, my = 0, mx = 0, mz = 0, yy = 0, yx = 0, yz = 0;
    for (let s = 0; s < S; s++) {
      if (!sn[s]) continue;
      const y = s, x = sx[s] / sn[s], z = sz[s] / sn[s];
      n++; my += y; mx += x; mz += z; yy += y * y; yx += y * x; yz += y * z;
    }
    const vy = yy - (my * my) / n || 1, bx = (yx - (my * mx) / n) / vy, bz = (yz - (my * mz) / n) / vy;
    const ax = (s) => mx / n + bx * (s - my / n), az = (s) => mz / n + bz * (s - my / n);
    // each vertex's slice, direction and distance from the axis
    const info = new Float32Array(verts.length * 3), rmax = new Float32Array(S * B);
    verts.forEach((v, k) => {
      const s = Math.floor((y1 - p[v * 3 + 1]) / SLICE), dx = p[v * 3] - ax(s), dz = p[v * 3 + 2] - az(s);
      const th = Math.atan2(dx, dz), b = Math.floor(((th + Math.PI) / (2 * Math.PI)) * B) % B, r = Math.hypot(dx, dz);
      info[k * 3] = s; info[k * 3 + 1] = b; info[k * 3 + 2] = r;
      rmax[s * B + b] = Math.max(rmax[s * B + b], r);
    });
    // the envelope, carried down slice by slice
    const env = rmax.slice(), keep = 1 - taper * SLICE;
    for (let s = 1; s < S; s++) for (let b = 0; b < B; b++) {
      if (!rmax[s * B + b]) continue;
      let up = 0;
      for (let u = s - 1; u >= 0 && !up; u--) up = env[u * B + b]; // nearest slice above with fabric
      env[s * B + b] = Math.max(rmax[s * B + b], up * keep);
    }
    verts.forEach((v, k) => {
      const s = info[k * 3], b = info[k * 3 + 1], r = info[k * 3 + 2];
      const grow = env[s * B + b] - rmax[s * B + b];
      if (grow <= 0 || r < 1e-6) return;
      // how much of the push applies in this direction
      const th = ((b + 0.5) / B) * 2 * Math.PI - Math.PI, off = Math.min(Math.abs(th), Math.PI - Math.abs(th));
      let w = p[v * 3 + 1] < fullBelow ? 1 : Math.min(1, Math.max(0, (arc - off) / 0.35));
      if (!w) return;
      const dx = p[v * 3] - ax(s), dz = p[v * 3 + 2] - az(s);
      push[v * 3] += (dx / r) * grow * w; push[v * 3 + 2] += (dz / r) * grow * w;
    });
  }
  if (topo) blur(push, topo, 12);
  for (let i = 0; i < p.length; i++) p[i] += push[i];
  geo.computeVertexNormals();
}

// average a per-vertex vector field with its neighbours, a few times over
function blur(f, { start, adj }, iterations) {
  const n = f.length / 3, next = new Float32Array(f.length);
  for (let it = 0; it < iterations; it++) {
    for (let i = 0; i < n; i++) {
      const s = start[i], e = start[i + 1];
      for (let k = 0; k < 3; k++) {
        let a = f[i * 3 + k];
        for (let j = s; j < e; j++) a += f[adj[j] * 3 + k];
        next[i * 3 + k] = a / (e - s + 1);
      }
    }
    f.set(next);
  }
}

// ---------- a clean surface ----------
// Taubin smoothing (a step in, then a slightly bigger step out) irons out small dents and
// creases without shrinking the garment, as plain smoothing would
export function smooth(geo, { start, adj }, iterations = 6) {
  const p = geo.getAttribute("position").array, n = p.length / 3, d = new Float32Array(p.length);
  for (let it = 0; it < iterations * 2; it++) {
    const f = it % 2 ? -0.53 : 0.5;
    for (let i = 0; i < n; i++) {
      const s = start[i], e = start[i + 1];
      for (let k = 0; k < 3; k++) {
        if (e === s) { d[i * 3 + k] = 0; continue; }
        let a = 0;
        for (let j = s; j < e; j++) a += p[adj[j] * 3 + k];
        d[i * 3 + k] = (a / (e - s) - p[i * 3 + k]) * f;
      }
    }
    for (let i = 0; i < p.length; i++) p[i] += d[i];
  }
  geo.computeVertexNormals();
}

// ---------- a stiff panel ----------
// plain smoothing over some vertices (the fly of a pair of trousers), weighted 0 to 1, so
// the panel lies flat over whatever is under it rather than taking its shape
export function flatten(geo, { start, adj }, weight, iterations = 80) {
  const p = geo.getAttribute("position").array, n = p.length / 3, next = new Float32Array(p.length);
  for (let it = 0; it < iterations; it++) {
    next.set(p);
    for (let i = 0; i < n; i++) {
      const w = weight[i], s = start[i], e = start[i + 1];
      if (!w || e === s) continue;
      for (let k = 0; k < 3; k++) {
        let a = 0;
        for (let j = s; j < e; j++) a += p[adj[j] * 3 + k];
        next[i * 3 + k] = p[i * 3 + k] + (a / (e - s) - p[i * 3 + k]) * 0.6 * w;
      }
    }
    p.set(next);
  }
  geo.computeVertexNormals();
}
