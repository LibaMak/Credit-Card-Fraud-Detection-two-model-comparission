// The comparison sheet: headline, bars, confusion matrices, ROC curves and the full table (Improved + 21 Baselines).
import {IMP_A, IMP_B, IMP_C, BASE_A, BASE_B, MODELS, FRAUDS, META, TOTAL_WEIGHTS_MB, eur} from './data.js';

const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
const svg = (tag, at, text) => { const e = document.createElementNS('http://www.w3.org/2000/svg', tag); for (const k in at) e.setAttribute(k, at[k]); if (text !== undefined) e.textContent = text; return e; };
const f4 = v => v === null || v === undefined ? '–' : Number(v).toFixed(4);
const f3 = v => v === null || v === undefined ? '–' : Number(v).toFixed(3);

function bars(title, sub, key) {
  const rows = [
    [BASE_A, 'Paper A Baseline', 'base'],
    [BASE_B, 'Paper B Baseline', 'b raw'],
    [IMP_A, 'Model A (XGBoost)', 'a'],
    [IMP_B, 'Model B (MLP)', 'b'],
    [IMP_C, 'Chief Model C', 'c'],
  ];
  const box = el('figure', 'chart');
  const max = Math.max(...rows.map(r => r[0][key]));
  box.append(el('h3', '', title), el('p', 'sub', sub));
  for (const [m, name, cls] of rows) {
    const r = el('div', 'hbar'), t = el('span', 'track'), i = el('i', cls);
    i.style.width = Math.max(1, m[key] / max * 100) + '%';
    t.append(i, el('b', '', m[key]));
    r.append(el('span', '', name), t);
    r.title = `${name}: ${m[key]}`;
    box.append(r);
  }
  return box;
}

// Baseline ROC curves from metrics.json (thinned curve + exact measured point).
const atCut = m => [m.fp / (m.fp + m.tn), m.tp / (m.tp + m.fn)];
const curve = m => {
  const p = m.roc_curve.fpr.map((v, i) => [v, m.roc_curve.tpr[i]]);
  p.push(atCut(m));
  p.sort((u, v) => u[0] - v[0] || u[1] - v[1]);
  return {fpr: p.map(q => q[0]), tpr: p.map(q => q[1])};
};
const CURVE = new Map([BASE_A, BASE_B].map(m => [m, curve(m)]));
const tprAt = (m, x) => {
  const {fpr, tpr} = CURVE.get(m);
  let i = 0; while (i < fpr.length - 1 && fpr[i + 1] <= x) i++;
  if (i === fpr.length - 1) return tpr[i];
  const w = fpr[i + 1] - fpr[i];
  return w ? tpr[i] + (tpr[i + 1] - tpr[i]) * (x - fpr[i]) / w : tpr[i];
};

function roc() {
  const box = el('figure', 'chart wide'), W = 640, H = 330, L = 52, Rr = 16, T = 14, Bm = 46; let max = .1;
  box.append(
    el('h3', '', 'Baseline ROC curves on the test set'),
    el('p', 'sub', `Untouched Paper A (AUC ${BASE_A.roc_auc.toFixed(3)}) & Paper B (AUC ${BASE_B.roc_auc.toFixed(3)}) baselines at cut-off ${META.threshold.toFixed(2)}. Improved deployed models reach ROC-AUC ${IMP_A.roc_auc.toFixed(3)} (Model A), ${IMP_B.roc_auc.toFixed(3)} (Model B) and ${IMP_C.roc_auc.toFixed(3)} (Chief C, PR-AUC ${IMP_C.pr_auc.toFixed(3)}).`)
  );
  const ctl = el('div', 'row'), read = el('p', 'read');
  const s = svg('svg', {viewBox: `0 0 ${W} ${H}`, role: 'img', tabindex: 0, 'aria-label': 'Baseline ROC curves of Paper A and Paper B. Use left and right arrow keys to read values.'});
  let at = .02;
  const x = v => L + v / max * (W - L - Rr), y = v => T + (1 - v) * (H - T - Bm), P = v => (v * 100).toFixed(max > .5 ? 0 : 1) + '%';
  const legend = el('div', 'legend');
  for (const [n, c] of [['Paper A Baseline', 'a'], ['Paper B Baseline', 'b']]) { const q = el('span'); q.append(el('i', c), n); legend.append(q); }
  const point = () => {
    s.querySelector('.hair')?.remove();
    const g = svg('g', {class: 'hair'});
    g.append(svg('line', {x1: x(at), x2: x(at), y1: T, y2: H - Bm}));
    for (const [m, c] of [[BASE_A, 'a'], [BASE_B, 'b']]) g.append(svg('circle', {cx: x(at), cy: y(tprAt(m, at)), r: 4.5, class: c}));
    s.append(g);
    read.textContent = `Stopping ${P(at)} of honest customers catches ${(tprAt(BASE_A, at) * 100).toFixed(0)}% of frauds with Paper A baseline and ${(tprAt(BASE_B, at) * 100).toFixed(0)}% with Paper B baseline.`;
  };
  function paint() {
    s.replaceChildren();
    for (let i = 0; i <= 4; i++) { const v = i / 4; s.append(svg('line', {class: 'grid', x1: L, x2: W - Rr, y1: y(v), y2: y(v)}), svg('text', {x: L - 8, y: y(v) + 4, 'text-anchor': 'end'}, v * 100 + '%')); }
    for (let i = 0; i <= 5; i++) { const v = max * i / 5; s.append(svg('text', {x: x(v), y: H - Bm + 20, 'text-anchor': i === 5 ? 'end' : 'middle'}, (v * 100).toFixed(0) + '%')); }
    s.append(svg('text', {x: (L + W - Rr) / 2, y: H - 6, 'text-anchor': 'middle'}, 'Honest customers stopped'));
    for (const [m, c] of [[BASE_A, 'a'], [BASE_B, 'b']]) {
      const {fpr, tpr} = CURVE.get(m), pts = fpr.map((v, i) => [v, tpr[i]]).filter(p => p[0] <= max);
      if (max < 1) pts.push([max, tprAt(m, max)]);
      s.append(svg('path', {class: c, d: 'M' + pts.map(p => `${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join('L')}));
      const [u, v] = atCut(m);
      s.append(svg('circle', {class: 'ring ' + c, cx: x(u), cy: y(v), r: 7}));
    }
    point();
  }
  const move = v => { at = Math.min(max, Math.max(0, v)); point(); };
  s.addEventListener('pointermove', e => { const r = s.getBoundingClientRect(); move(((e.clientX - r.left) / r.width * W - L) / (W - L - Rr) * max); });
  s.addEventListener('keydown', e => { const d = {ArrowLeft: -1, ArrowRight: 1}[e.key]; if (d) { e.preventDefault(); move(at + d * max / 50); } });
  const bs = [['Up to 10% stopped', .1], ['Full curve', 1]].map(([t, v]) => {
    const b = el('button', '', t); b.type = 'button'; b.setAttribute('aria-pressed', v === max);
    b.onclick = () => { max = v; at = Math.min(at, max); bs.forEach(q => q.setAttribute('aria-pressed', q === b)); paint(); };
    ctl.append(b); return b;
  });
  box.append(ctl, legend, s, read); paint(); return box;
}

function matrix(imp, name) {
  const m = imp.at_tuned;
  const ci = imp.bootstrap_ci_95?.f1;
  const box = el('figure', 'chart'), t = el('table', 'matrix'), n = v => v.toLocaleString('en-US');
  const row = (h, ...c) => { const r = el('tr'); r.append(el('th', '', h), ...c.map(([v, w, cls]) => { const d = el('td', cls); d.append(el('b', '', n(v)), w); return d; })); return r; };
  const hr = el('tr'); hr.append(el('th'), el('th', '', 'Stopped'), el('th', '', 'Approved'));
  t.append(hr, row('Fraud', [m.tp, 'caught', 'right'], [m.fn, 'missed', 'wrong']), row('Honest', [m.fp, 'wrongly stopped', 'wrong'], [m.tn, 'let through', 'right']));
  const sub = `Cut ${f3(m.threshold)} · Test cost ${eur(m.total_cost_eur)}` + (ci ? ` · F1 ${f3(m.f1)} (95% CI ${f3(ci.low)}–${f3(ci.high)})` : '');
  box.append(el('h3', '', `${name}`), el('p', 'sub', sub), t);
  return box;
}

const COLS = [['Precision', 'precision'], ['Recall', 'recall'], ['F1', 'f1'], ['Specificity', 'specificity'], ['ROC-AUC', 'roc_auc'], ['PR-AUC', 'pr_auc'], ['Size MB', 'model_size_mb']];
function table() {
  const box = el('section'), head = el('div', 'thead'), lab = el('label', 'all'), chk = el('input'), wrap = el('div', 'scroll'), t = el('table'), tb = el('tbody'), hr = el('tr');
  chk.type = 'checkbox'; lab.append(chk, `Show all ${MODELS.length} baseline models`);
  head.append(el('h3', '', 'Every measure'), lab);
  for (const n of ['Model', 'Paper', 'Threshold / Strategy', ...COLS.map(c => c[0])]) hr.append(el('th', '', n));
  const th = el('thead'); th.append(hr); t.append(th, tb); wrap.tabIndex = 0; wrap.append(t);
  const foot = el('p', 'sub', `* ${TOTAL_WEIGHTS_MB.toFixed(3)} MB is the combined browser-exported weights bundle for all deployed models. Untouched 15% test split (${META.test_rows.toLocaleString('en-US')} transactions, ${FRAUDS} frauds).`);
  box.append(head, wrap, foot);

  const fill = () => {
    const out = [];
    for (const imp of [IMP_A, IMP_B, IMP_C]) {
      const addRow = (obj, label, used) => {
        const r = el('tr', used ? 'used' : '');
        const n = el('td', '', imp.display_name);
        if (used) n.append(el('small', '', ' IMPROVED'));
        r.append(
          n,
          el('td', '', imp.paper_family),
          el('td', '', label),
          ...COLS.map(c => el('td', '', c[1] === 'model_size_mb' ? `${TOTAL_WEIGHTS_MB.toFixed(3)}*` : f4(obj[c[1]])))
        );
        out.push(r);
      };
      addRow(imp.at_tuned, `Tuned (${f3(imp.at_tuned.threshold)})`, true);
      addRow(imp.at_0_5, 'Default (0.500)', false);
    }
    const baseList = chk.checked ? MODELS : [BASE_A, BASE_B];
    for (const m of baseList) {
      const isBase = m === BASE_A || m === BASE_B;
      const r = el('tr', '');
      const n = el('td', '', m.model);
      if (isBase) n.append(el('small', '', m === BASE_A ? ' Baseline A' : ' Baseline B'));
      r.append(n, el('td', '', `Paper ${m.paper}`), el('td', '', m.strategy), ...COLS.map(c => el('td', '', f4(m[c[1]]))));
      out.push(r);
    }
    tb.replaceChildren(...out);
  };
  chk.onchange = fill; fill(); return box;
}

export function fillComparison(root) {
  const head = el('header'), pair = el('div', 'pair');
  const dropA = Math.round((1 - IMP_A.fp / BASE_A.fp) * 100);
  const dropC = Math.round((1 - IMP_C.fp / BASE_A.fp) * 100);
  head.append(
    el('h2', '', `False alarms dropped ${dropA}%–${dropC}%: from ${BASE_A.fp} down to ${IMP_A.fp} (Model A) and ${IMP_C.fp} (Chief C)`),
    el('p', '', `On ${META.test_rows.toLocaleString('en-US')} untouched test transactions (${FRAUDS} frauds), deployed Model A (XGBoost Tuned, cut ${f3(IMP_A.threshold)}) catches ${IMP_A.tp}/${FRAUDS} frauds at F1 ${f3(IMP_A.f1)} (lowest cost ${eur(IMP_A.total_cost_eur)}). Chief Model C (Soft-Vote) reaches Precision ${f3(IMP_C.precision)} and F1 ${f3(IMP_C.f1)} with only ${IMP_C.fp} false alarms.`)
  );
  pair.append(
    bars('Innocent customers stopped (FP)', 'Fewer is better (out of ' + META.test_legit.toLocaleString('en-US') + ')', 'fp'),
    bars('Frauds missed (FN)', `Fewer is better (out of ${FRAUDS})`, 'fn')
  );
  const grids = el('div', 'three');
  grids.append(
    matrix(IMP_A, 'Model A · XGBoost Tuned'),
    matrix(IMP_B, 'Model B · MLP Neural'),
    matrix(IMP_C, 'Chief Model C · Soft-Vote')
  );
  root.prepend(head, pair, grids, roc(), table());
}
