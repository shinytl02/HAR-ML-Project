// 행동 인식 핵심 로직 (브라우저 + Node 공용)
// features.py 와 '완전히 동일한' 계산을 하도록 작성 (numpy 기본 동작과 일치시킴)
(function (root) {
  const FS = 20.0;
  const BANDS = [[0.5, 1.5], [1.5, 2.5], [2.5, 3.5], [3.5, 5.0], [5.0, 8.0]];

  const mean = (x) => x.reduce((a, b) => a + b, 0) / x.length;
  const std = (x) => { const m = mean(x); return Math.sqrt(x.reduce((a, b) => a + (b - m) * (b - m), 0) / x.length); };
  function percentile(x, p) {                      // numpy 'linear' 방식
    const s = Float64Array.from(x).sort();
    const pos = (s.length - 1) * p / 100, lo = Math.floor(pos), hi = Math.ceil(pos);
    return s[lo] + (s[hi] - s[lo]) * (pos - lo);
  }
  function stats(x, p, out) {
    let mad = 0; for (let i = 1; i < x.length; i++) mad += Math.abs(x[i] - x[i - 1]);
    out[p + '_mean'] = mean(x); out[p + '_std'] = std(x);
    out[p + '_min'] = Math.min(...x); out[p + '_max'] = Math.max(...x);
    out[p + '_p10'] = percentile(x, 10); out[p + '_p25'] = percentile(x, 25); out[p + '_p50'] = percentile(x, 50);
    out[p + '_p75'] = percentile(x, 75); out[p + '_p90'] = percentile(x, 90);
    out[p + '_mad'] = mad / (x.length - 1);
  }
  function spectral(x0, p, out) {
    const n = x0.length, m = mean(x0), x = x0.map((v) => v - m);
    const K = Math.floor(n / 2) + 1, spec = new Float64Array(K), freqs = new Float64Array(K);
    for (let k = 0; k < K; k++) {                  // rfft 파워 스펙트럼
      let re = 0, im = 0;
      for (let t = 0; t < n; t++) { const a = -2 * Math.PI * k * t / n; re += x[t] * Math.cos(a); im += x[t] * Math.sin(a); }
      spec[k] = (re * re + im * im) / n; freqs[k] = k * FS / n;
    }
    let total = 1e-9; for (let k = 1; k < K; k++) total += spec[k];
    for (const [lo, hi] of BANDS) {
      let s = 0; for (let k = 0; k < K; k++) if (freqs[k] >= lo && freqs[k] < hi) s += spec[k];
      out[`${p}_band_${lo.toFixed(1)}_${hi.toFixed(1)}`] = s / total;
    }
    let best = 1; for (let k = 2; k < K; k++) if (spec[k] > spec[best]) best = k;
    out[p + '_domfreq'] = freqs[best];
    out[p + '_energy'] = total / n;
  }

  // acc, gyr: 길이 N 배열, 원소는 [x,y,z]  (acc: m/s^2 중력 포함, gyr: rad/s), 20Hz
  function windowFeatures(acc, gyr) {
    const n = acc.length, f = {};
    const g = [0, 1, 2].map((j) => mean(acc.map((a) => a[j])));
    const gn = Math.hypot(...g) + 1e-9, gu = g.map((v) => v / gn);
    const amag = acc.map((a) => Math.hypot(...a));
    const vert = acc.map((a) => a[0] * gu[0] + a[1] * gu[1] + a[2] * gu[2]);
    const horiz = acc.map((a, i) => Math.hypot(a[0] - vert[i] * gu[0], a[1] - vert[i] * gu[1], a[2] - vert[i] * gu[2]));
    const gmag = gyr.map((w) => Math.hypot(...w));
    stats(amag, 'amag', f); stats(vert.map((v) => v - gn), 'avert', f); stats(horiz, 'ahoriz', f); stats(gmag, 'gmag', f);
    spectral(amag, 'amag', f); spectral(vert, 'avert', f); spectral(gmag, 'gmag', f);
    f.grav_x = Math.abs(g[0]) / gn; f.grav_y = Math.abs(g[1]) / gn; f.grav_z = Math.abs(g[2]) / gn; f.grav_norm = gn;
    const c = [0, 1, 2].map((j) => acc.map((a) => a[j] - g[j]));
    const sd = c.map((col) => Math.sqrt(col.reduce((s, v) => s + v * v, 0) / n) + 1e-9);
    const corr = (i, j) => Math.abs(c[i].reduce((s, v, t) => s + v * c[j][t], 0) / n / (sd[i] * sd[j]));
    f.corr_xy = corr(0, 1); f.corr_xz = corr(0, 2); f.corr_yz = corr(1, 2);
    return f;
  }

  function predictProba(model, feat) {
    const x = model.features.map((name) => feat[name]);
    const C = model.classes.length, prob = new Array(C).fill(0);
    for (const t of model.trees) {
      let node = 0;
      while (t.l[node] !== -1) node = x[t.f[node]] <= t.t[node] ? t.l[node] : t.r[node];
      for (let k = 0; k < C; k++) prob[k] += t.v[node][k];
    }
    return prob.map((p) => p / model.trees.length);
  }

  // 불규칙한 타임스탬프 샘플 → 20Hz 균등 격자 (선형 보간, np.interp 와 동일)
  function resample(ts, vals, t0, n) {
    const out = []; let j = 0;
    for (let i = 0; i < n; i++) {
      const t = t0 + i * 1000 / FS;
      while (j < ts.length - 2 && ts[j + 1] < t) j++;
      if (t <= ts[0]) { out.push(vals[0].slice()); continue; }
      if (t >= ts[ts.length - 1]) { out.push(vals[vals.length - 1].slice()); continue; }
      const r = (t - ts[j]) / (ts[j + 1] - ts[j]);
      out.push([0, 1, 2].map((k) => vals[j][k] + (vals[j + 1][k] - vals[j][k]) * r));
    }
    return out;
  }

  const api = { windowFeatures, predictProba, resample, FS };
  if (typeof module !== 'undefined') module.exports = api; else root.HAR = api;
})(this);
