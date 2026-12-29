// The comparison sheet: headline, bars, ROC curves and the table of every model.
import {MODEL_A as A, MODEL_B as B, MODEL_B_RAW as RAW, MODELS, FRAUDS, META} from './data.js';
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
const svg = (tag, at, text) => { const e = document.createElementNS('http://www.w3.org/2000/svg', tag); for (const k in at) e.setAttribute(k, at[k]); if (text !== undefined) e.textContent = text; return e; };
const f4 = v => v === null || v === undefined ? '–' : Number(v).toFixed(4);

function bars(title, sub, key) {
  const box = el('figure', 'chart'), max = Math.max(A[key], B[key], RAW[key]); box.append(el('h3', '', title), el('p', 'sub', sub));
  for (const [m, name, cls] of [[A, 'Model A', 'a'], [B, 'Model B', 'b'], [RAW, 'Model B, no resampling', 'b raw']]) { const r = el('div', 'hbar'), t = el('span', 'track'), i = el('i', cls); i.style.width = Math.max(1, m[key] / max * 100) + '%'; t.append(i, el('b', '', m[key])); r.append(el('span', '', name), t); r.title = `${name}: ${m[key]}`; box.append(r); }
  return box;
}

// metrics.json keeps a thinned curve, which skips the point each model really runs at, so that measured point is added back.
const atCut = m => [m.fp / (m.fp + m.tn), m.tp / (m.tp + m.fn)];
const curve = m => { const p = m.roc_curve.fpr.map((v, i) => [v, m.roc_curve.tpr[i]]); p.push(atCut(m)); p.sort((u, v) => u[0] - v[0] || u[1] - v[1]); return {fpr: p.map(q => q[0]), tpr: p.map(q => q[1])}; };
const CURVE = new Map([A, B].map(m => [m, curve(m)]));
const tprAt = (m, x) => { const {fpr, tpr} = CURVE.get(m); let i = 0; while (i < fpr.length - 1 && fpr[i + 1] <= x) i++; if (i === fpr.length - 1) return tpr[i]; const w = fpr[i + 1] - fpr[i]; return w ? tpr[i] + (tpr[i + 1] - tpr[i]) * (x - fpr[i]) / w : tpr[i]; };
function roc() {
  const box = el('figure', 'chart wide'), W = 640, H = 330, L = 52, Rr = 16, T = 14, Bm = 46; let max = .1;
  box.append(el('h3', '', 'Frauds caught as more honest customers are stopped'), el('p', 'sub', `ROC curves on the test set. Area under the curve: Model A ${A.roc_auc.toFixed(3)}, Model B ${B.roc_auc.toFixed(3)}. Rings mark the cut-off of ${META.threshold.toFixed(2)} used above.`));
  const ctl = el('div', 'row'), read = el('p', 'read'), s = svg('svg', {viewBox: `0 0 ${W} ${H}`, role: 'img', tabindex: 0, 'aria-label': 'ROC curves of Model A and Model B. Use left and right arrow keys to read values.'}); let at = .02;
  const x = v => L + v / max * (W - L - Rr), y = v => T + (1 - v) * (H - T - Bm), P = v => (v * 100).toFixed(max > .5 ? 0 : 1) + '%';
  const legend = el('div', 'legend'); for (const [n, c] of [['Model A', 'a'], ['Model B', 'b']]) { const q = el('span'); q.append(el('i', c), n); legend.append(q); }
  const point = () => { s.querySelector('.hair')?.remove(); const g = svg('g', {class: 'hair'}); g.append(svg('line', {x1: x(at), x2: x(at), y1: T, y2: H - Bm})); for (const [m, c] of [[A, 'a'], [B, 'b']]) g.append(svg('circle', {cx: x(at), cy: y(tprAt(m, at)), r: 4.5, class: c})); s.append(g); read.textContent = `Stopping ${P(at)} of honest customers catches ${(tprAt(A, at) * 100).toFixed(0)}% of frauds with Model A and ${(tprAt(B, at) * 100).toFixed(0)}% with Model B.`; };
  function paint() {
    s.replaceChildren(); for (let i = 0; i <= 4; i++) { const v = i / 4; s.append(svg('line', {class: 'grid', x1: L, x2: W - Rr, y1: y(v), y2: y(v)}), svg('text', {x: L - 8, y: y(v) + 4, 'text-anchor': 'end'}, v * 100 + '%')); }
    for (let i = 0; i <= 5; i++) { const v = max * i / 5; s.append(svg('text', {x: x(v), y: H - Bm + 20, 'text-anchor': i === 5 ? 'end' : 'middle'}, (v * 100).toFixed(0) + '%')); }
    s.append(svg('text', {x: (L + W - Rr) / 2, y: H - 6, 'text-anchor': 'middle'}, 'Honest customers stopped'));
    for (const [m, c] of [[A, 'a'], [B, 'b']]) { const {fpr, tpr} = CURVE.get(m), pts = fpr.map((v, i) => [v, tpr[i]]).filter(p => p[0] <= max); if (max < 1) pts.push([max, tprAt(m, max)]); s.append(svg('path', {class: c, d: 'M' + pts.map(p => `${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join('L')})); const [u, v] = atCut(m); s.append(svg('circle', {class: 'ring ' + c, cx: x(u), cy: y(v), r: 7})); }
    point();
  }
  const move = v => { at = Math.min(max, Math.max(0, v)); point(); };
  s.addEventListener('pointermove', e => { const r = s.getBoundingClientRect(); move(((e.clientX - r.left) / r.width * W - L) / (W - L - Rr) * max); });
  s.addEventListener('keydown', e => { const d = {ArrowLeft: -1, ArrowRight: 1}[e.key]; if (d) { e.preventDefault(); move(at + d * max / 50); } });
  const bs = [['Up to 10% stopped', .1], ['Full curve', 1]].map(([t, v]) => { const b = el('button', '', t); b.type = 'button'; b.setAttribute('aria-pressed', v === max); b.onclick = () => { max = v; at = Math.min(at, max); bs.forEach(q => q.setAttribute('aria-pressed', q === b)); paint(); }; ctl.append(b); return b; });
  box.append(ctl, legend, s, read); paint(); return box;
}

function matrix(m, name) {
  const box = el('figure', 'chart'), t = el('table', 'matrix'), n = v => v.toLocaleString('en-US'), row = (h, ...c) => { const r = el('tr'); r.append(el('th', '', h), ...c.map(([v, w, cls]) => { const d = el('td', cls); d.append(el('b', '', n(v)), w); return d; })); return r; };
  const hr = el('tr'); hr.append(el('th'), el('th', '', 'Stopped'), el('th', '', 'Approved'));
  t.append(hr, row('Fraud', [m.tp, 'caught', 'right'], [m.fn, 'missed', 'wrong']), row('Honest', [m.fp, 'wrongly stopped', 'wrong'], [m.tn, 'let through', 'right'])); box.append(el('h3', '', `${name}: every decision`), t); return box;
}

const COLS = [['Precision', 'precision'], ['Recall', 'recall'], ['F1', 'f1'], ['Specificity', 'specificity'], ['ROC-AUC', 'roc_auc'], ['PR-AUC', 'pr_auc'], ['CPU ms', 'inference_ms_cpu'], ['GPU ms', 'inference_ms_gpu'], ['Size MB', 'model_size_mb']];
function table() {
  const box = el('section'), head = el('div', 'thead'), lab = el('label', 'all'), chk = el('input'), wrap = el('div', 'scroll'), t = el('table'), tb = el('tbody'), hr = el('tr'); chk.type = 'checkbox'; lab.append(chk, `Show all ${MODELS.length} models`); head.append(el('h3', '', 'Every measure'), lab);
  for (const n of ['Model', 'Paper', 'Training data', ...COLS.map(c => c[0])]) hr.append(el('th', '', n)); const th = el('thead'); th.append(hr); t.append(th, tb); wrap.tabIndex = 0; wrap.append(t); box.append(head, wrap);
  const fill = () => tb.replaceChildren(...(chk.checked ? MODELS : [A, B]).map(m => { const r = el('tr', m === A || m === B ? 'used' : ''); const n = el('td', '', m.model); if (chk.checked && (m === A || m === B)) n.append(el('small', '', m === A ? ' Model A' : ' Model B')); r.append(n, el('td', '', m.paper), el('td', '', m.strategy), ...COLS.map(c => el('td', '', f4(m[c[1]])))); return r; }));
  chk.onchange = fill; fill(); return box;
}

export function fillComparison(root) {
  const head = el('header'), pair = el('div', 'pair');
  head.append(el('h2', '', `Model B catches nearly as many frauds and stops ${Math.round((1 - B.fp / A.fp) * 100)}% fewer innocent customers`), el('p', '', `Model A caught ${A.tp} of ${FRAUDS} test frauds and Model B caught ${B.tp}. But Model A wrongly stopped ${A.fp} honest customers against ${B.fp} for Model B, out of ${META.test_legit.toLocaleString('en-US')}.`));
  pair.append(bars('Innocent customers stopped', 'Fewer is better', 'fp'), bars('Frauds missed', `Fewer is better, out of ${FRAUDS}`, 'fn'));
  const grids = el('div', 'pair'); grids.append(matrix(A, 'Model A'), matrix(B, 'Model B'));
  root.prepend(head, pair, grids, roc(), table());
}
