// The body model from analysis.ipynb: measurements (cm) from height, weight and the sliders.

// ---------- measurements ----------
export function predict(model, frame, height, weight, sliders = {}) {
  const f = model.frames[frame];
  const T = model.targets;
  const log = T.map((_, i) => f.intercept[i] + f.coef_height[i] * Math.log(height) + f.coef_weight[i] * Math.log(weight));
  const obs = Object.entries(sliders).filter(([, v]) => Math.abs(v) > 1e-6)
    .map(([k, v]) => [T.indexOf(model.sliders[k]), v]);
  if (obs.length) {
    // condition the residuals on the slider values (multivariate normal)
    const C = f.cov;
    const idx = obs.map(([i]) => i);
    const xo = obs.map(([i, v]) => v * Math.sqrt(C[i][i]));
    const Coo = idx.map((i) => idx.map((j) => C[i][j]));
    const a = solve(Coo, xo);
    for (let r = 0; r < T.length; r++) log[r] += idx.reduce((s, j, k) => s + C[r][j] * a[k], 0);
  }
  const m = { Height: height, Weight: weight };
  T.forEach((t, i) => (m[t] = Math.exp(log[i])));
  return m;
}

// Gaussian elimination for the small (at most 4 x 4) system
function solve(A, b) {
  const n = b.length, M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
    x[r] = s / M[r][r];
  }
  return x;
}
