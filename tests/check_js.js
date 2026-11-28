// The page's Bayesian functions (site/sim.js) must match abx/bayes.py and abx/archive.py.
// Reference values: python -m tests.make_js_reference
const B = require('../site/sim.js');
const R = require('./js_reference.json');
let bad = 0;
function eq(name, js, py, tol) { if (!(Math.abs(js - py) <= tol)) { bad++; console.log('DIFF', name, js, py); } }
for (const c of R.ab) {
  const [ca, na, cb, nb] = c.in;
  eq('p ' + c.in, B.probBBeatsA(ca, na, cb, nb), c.p, 1e-9);
  const L = B.expectedLoss(ca, na, cb, nb);
  eq('la ' + c.in, L[0], c.la, 1e-9); eq('lb ' + c.in, L[1], c.lb, 1e-9);
  const r = B.rope(ca, na, cb, nb, 0.005);
  eq('lo ' + c.in, r.lo, c.lo, 1e-12); eq('hi ' + c.in, r.hi, c.hi, 1e-12);
  if (r.decision !== c.decision) { bad++; console.log('DECISION', c.in, r.decision, c.decision); }
  eq('srm ' + c.in, Math.log(B.srm(na, nb)), Math.log(c.srm), 1e-8);
}
for (const c of R.mix) {
  eq('mixp ' + c.in, B.mixtureProbPositive(c.in[0], c.in[1], R.prior), c.p, 1e-6);
  eq('mixm ' + c.in, B.mixturePosteriorMean(c.in[0], c.in[1], R.prior), c.m, 1e-12);
}
for (const c of R.assure) {
  eq('aflat ' + c.in, B.assuranceFlat(c.in[0], c.in[1], 0.95), c.flat, 1e-6);
  eq('amix ' + c.in, B.assuranceMixture(c.in[0], c.in[1], R.prior, 0.95), c.mix, 1e-5);
}
for (const c of R.n) { const n = B.classicalN(c.in[0], c.in[1], 0.05, 0.8, c.in[2]); if (n !== c.n) { bad++; console.log('N', c.in, n, c.n); } }
const total = R.ab.length * 7 + R.mix.length * 2 + R.assure.length * 2 + R.n.length;
console.log(total, 'checks,', bad, 'mismatches');
process.exit(bad ? 1 : 0);
