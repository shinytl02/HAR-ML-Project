const HAR = require('./har.js'); const fs = require('fs');
const model = JSON.parse(fs.readFileSync('model.json')); const fx = JSON.parse(fs.readFileSync('parity_fixtures.json'));
let maxRel = 0, worst = '', maxP = 0, agree = 0;
for (const c of fx) {
  const f = HAR.windowFeatures(c.acc, c.gyr);
  for (const k of model.features) {
    const a = f[k], b = c.feat[k]; if (a === undefined) throw new Error('missing feature ' + k);
    const rel = Math.abs(a - b) / (Math.abs(b) + 1e-6); if (rel > maxRel) { maxRel = rel; worst = k; }
  }
  const p = HAR.predictProba(model, f);
  p.forEach((v, i) => { maxP = Math.max(maxP, Math.abs(v - c.proba[i])); });
  if (p.indexOf(Math.max(...p)) === c.proba.indexOf(Math.max(...c.proba))) agree++;
}
console.log(`windows ${fx.length} | max feature rel diff ${maxRel.toExponential(2)} (${worst}) | max proba diff ${maxP.toExponential(2)} | argmax agree ${agree}/${fx.length}`);
// resample sanity: irregular 60Hz stream -> 20Hz
const ts = [], v = []; for (let i = 0; i < 300; i++) { ts.push(i * 16.7); v.push([Math.sin(i / 10), 0, 9.8]); }
const r = HAR.resample(ts, v, 0, 100); console.log('resample ok', r.length, r[50].map((x) => x.toFixed(3)).join(','));
