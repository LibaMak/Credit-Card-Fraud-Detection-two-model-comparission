// Controls, side panels and the comparison sheet. The 3D scene lives in bank.js.
import * as D from './data.js';
import * as audio from './audio.js';
import {predict} from './api.js';
import {fillComparison} from './compare.js';

const $ = id => document.getElementById(id), {money, pct} = D;
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
const pick = a => a[Math.floor(Math.random() * a.length)];
let bank = null, cut = .5, job = 0, streaming = false, lastCard = null;

fillComparison($('sheet-body'));

// ---------- who can walk in at the current cut-off
const both = c => [c.a >= cut, c.b >= cut];
const KINDS = [
  {id: 'honest', label: 'Honest customer', ok: c => c.true_label === 0 && !both(c).includes(true)},
  {id: 'fraud', label: 'Fraud', ok: c => c.true_label === 1 && !both(c).includes(false)},
  {id: 'split', label: 'Models disagree', ok: c => c.a >= cut !== c.b >= cut},
  {id: 'missed', label: 'Fraud that slips through', ok: c => c.true_label === 1 && !both(c).includes(true)}];
const pool = k => { const real = D.SAMPLES.filter(k.ok); return real.length ? real : k.id === 'split' && k.ok(D.BORDERLINE) ? [D.BORDERLINE] : []; };
let previous = null;
const draw = k => { const p = pool(k), rest = p.filter(c => c !== previous); return previous = pick(rest.length ? rest : p); };
for (const k of KINDS) { const b = el('button', '', k.label); b.id = 'c-' + k.id; b.append(el('small')); b.onclick = () => serveOne(draw(k), b); $('who').append(b); }

function showCut() {
  $('cutv').textContent = cut.toFixed(2);
  for (const k of KINDS) { const p = pool(k), b = $('c-' + k.id); b.disabled = !p.length; b.lastChild.textContent = !p.length ? 'None at this cut-off' : p[0] === D.BORDERLINE ? 'Built example' : p.length === 1 ? '1 real case' : `${p.length} real cases`; }
  const n = (m, t) => D.SAMPLES.filter(c => c.true_label === t && c[m] >= cut).length, f = D.SAMPLES.filter(c => c.true_label === 1).length;
  $('n-desk').textContent = `Lower is stricter. On ${D.SAMPLES.length} real sample customers, Model A catches ${n('a', 1)} of ${f} frauds and wrongly stops ${n('a', 0)}; Model B catches ${n('b', 1)} and wrongly stops ${n('b', 0)}.`;
  preview();
}
$('cut').oninput = e => { cut = +e.target.value; bank?.setCut(cut); showCut(); };

// ---------- serving customers, one at a time or as a queue
const mark = b => document.querySelectorAll('#who button').forEach(x => x.setAttribute('aria-pressed', x === b));
const score = c => async () => { const r = await predict(c.features, cut); return {a: r.model_a.fraud_probability, b: r.model_b.fraud_probability}; };
function stopQueue() { job++; if (streaming) { streaming = false; $('stream').textContent = 'Live stream'; $('stream').setAttribute('aria-pressed', false); } }
function serveOne(c, b = null) { if (!bank) return; stopQueue(); audio.unlock(); mark(b); bank.go('desk'); return bank.play(c, score(c)); }
async function serveQueue(next) { if (!bank) return; const me = ++job; audio.unlock(); mark(null); bank.go('desk'); for (let c; me === job && (c = next());) if (!await bank.play(c, score(c), {quick: true})) break; if (me !== job) return false; stopQueue(); bank.settle(); return true; }
$('stream').onclick = () => { if (streaming) { stopQueue(); bank.stop(); bank.say('Stream stopped', 'Pick a customer, or start the stream again.'); return; } stopQueue(); streaming = true; $('stream').textContent = 'Stop stream'; $('stream').setAttribute('aria-pressed', true); serveQueue(() => pick(D.SAMPLES)); };
$('five').onclick = () => { stopQueue(); const q = [...D.SAMPLES].sort(() => Math.random() - .5).slice(0, 5); serveQueue(() => q.shift()); };

// ---------- rooms and tour
for (const k of ['ext', 'desk', 'vault']) $('go-' + k).onclick = () => { if (!bank) return; stopQueue(); audio.unlock(); mark(null); if (k !== 'desk') closePanel(); bank.go(k); };
$('enter').onclick = () => $('go-desk').click();
[0, 1, 2].forEach(i => $('v-' + i).onclick = () => { stopQueue(); bank.vaultStop(i); });
function lost() { stopQueue(); const o = el('div'), b = el('button', 'main', 'Reload the bank'); o.id = 'load'; o.append(el('p', '', 'The graphics card stopped drawing the 3D bank.'), b); b.onclick = () => location.reload(); $('stage').append(o); b.focus(); }
function room(k) { audio.rain(k === 'ext' && !matchMedia('(prefers-reduced-motion:reduce)').matches); for (const n of ['ext', 'desk', 'vault']) { $('go-' + n).setAttribute('aria-pressed', n === k); $('b-' + n).hidden = n !== k; } document.body.classList.toggle('vault', k === 'vault'); }
$('tour').onclick = async () => {
  if (!bank) return; stopQueue(); audio.unlock(); closePanel(); const me = ++job, live = () => me === job, rest = s => new Promise(r => setTimeout(r, s * 1000));
  await bank.go('desk');
  for (const k of KINDS) { if (!live()) return; if (!pool(k).length) continue; mark($('c-' + k.id)); const c = draw(k); if (!await bank.play(c, score(c))) return; }
  if (!live()) return; mark(null); await bank.go('vault');
  for (const i of [0, 1, 2]) { if (!live()) return; if (i) await bank.vaultStop(i); await rest(5); }
  if (live()) openSheet();
};

// ---------- side panel
let opener = null;
function openPanel(name, from) { const same = !$('panel').hidden && !$('p-' + name).hidden; if (same) return closePanel(); opener = from; for (const p of document.querySelectorAll('#panel section')) p.hidden = p.id !== 'p-' + name; $('panel').hidden = false; document.body.classList.add('panel'); $('panel').scrollTop = 0; $('p-' + name).querySelector('h2').focus(); for (const n of ['build', 'paste', 'log']) $('o-' + n).setAttribute('aria-expanded', n === name); }
function closePanel() { if ($('panel').hidden) return; $('panel').hidden = true; document.body.classList.remove('panel'); for (const n of ['build', 'paste', 'log']) $('o-' + n).setAttribute('aria-expanded', false); opener?.focus(); }
for (const n of ['build', 'paste', 'log']) $('o-' + n).onclick = e => openPanel(n, e.currentTarget);
$('close').onclick = closePanel; addEventListener('keydown', e => { if (e.key === 'Escape' && !$('sheet').open) closePanel(); });

// ---------- build a transaction
let f = D.presetFeatures(D.PRESETS.normal), previewId = 0;
for (const s of D.SIGNALS) {
  const l = el('label', 'sig'), o = el('output'), r = el('input'); r.type = 'range'; r.min = s.min; r.max = s.max; r.step = .1; r.id = 'v' + s.i; r.oninput = () => { f[s.i] = +r.value; o.textContent = f[s.i].toFixed(1); preview(); };
  l.append(el('span', '', 'V' + s.i), o, r); $('signals').append(l); s.show = () => { r.value = f[s.i]; o.textContent = f[s.i].toFixed(1); };
}
function showBuild() { $('amt').value = f[29].toFixed(2); const d = ((f[0] % 86400) + 86400) % 86400, z = n => String(Math.floor(n)).padStart(2, '0'); $('time').value = `${z(d / 3600)}:${z(d % 3600 / 60)}`; D.SIGNALS.forEach(s => s.show()); preview(); }
async function preview() { const id = ++previewId, {a, b} = await D.scoreLocal(f); if (id !== previewId) return; for (const [k, v] of [['a', a], ['b', b]]) { $('pre-' + k).textContent = pct(v); $('pre-' + k).className = v >= cut ? 'bad' : 'good'; $('pre-' + k + 't').textContent = v >= cut ? 'would stop it' : 'would approve it'; } }
$('amt').oninput = () => { if ($('amt').validity.valid && $('amt').value !== '') { f[29] = +$('amt').value; preview(); } };
$('time').oninput = () => { const [h, m] = $('time').value.split(':').map(Number); if (Number.isFinite(h + m)) { f[0] = Math.floor(f[0] / 86400) * 86400 + h * 3600 + m * 60; preview(); } };
document.querySelectorAll('[data-preset]').forEach(b => b.onclick = () => { f = D.presetFeatures(D.PRESETS[b.dataset.preset]); showBuild(); });
$('copy').onclick = () => { if (lastCard) { f = [...lastCard.features]; showBuild(); } };
$('build-form').onsubmit = e => { e.preventDefault(); serveOne({id: 'Your transaction', true_label: null, amount: f[29], features: [...f]}); };

// ---------- paste a list
$('paste-form').onsubmit = e => {
  e.preventDefault(); $('paste-err').textContent = '';
  try { const q = D.parseBatchFeatures($('rows').value), n = q.length; stopQueue(); $('paste-ok').textContent = n === 1 ? '1 customer is on the way.' : `${n} customers are on the way.`; serveQueue(() => q.shift()); } catch (err) { $('paste-ok').textContent = ''; $('paste-err').textContent = err.message; }
};

// ---------- desk log
let log = [], tally = null;
const nil = () => ({a: {caught: 0, missed: 0, wrong: 0}, b: {caught: 0, missed: 0, wrong: 0}, n: 0}); tally = nil();
function outcome({c, fa, fb}) {
  const t = c.true_label;
  if (fa !== fb) return ['Manager review', 'warn'];
  if (fa) return t === 0 ? ['Wrongly stopped', 'bad'] : t === 1 ? ['Fraud caught', 'good'] : ['Stopped', 'warn'];
  return t === 1 ? ['Missed fraud', 'bad'] : ['Approved', 'good'];
}
function record(c, r) {
  lastCard = c; $('copy').disabled = false; tally.n++;
  for (const [k, hit] of [['a', r.fa], ['b', r.fb]]) { if (c.true_label === 1) tally[k][hit ? 'caught' : 'missed']++; if (c.true_label === 0 && hit) tally[k].wrong++; }
  log.unshift({c, ...r}); log.length = Math.min(log.length, 40); showLog(); $('why').textContent = r.fa || r.fb ? 'Why was it stopped?' : 'Look at this card';
}
function showLog() {
  $('why').hidden = !log.length; $('o-log').textContent = tally.n ? `Desk log (${tally.n})` : 'Desk log'; $('empty').hidden = !!log.length; $('tally').hidden = $('reset').hidden = !log.length;
  for (const k of ['a', 'b']) for (const m in tally[k]) $(`t-${k}-${m}`).textContent = tally[k][m];
  $('rows-log').replaceChildren(...log.map(r => {
    if (r.row) return r.row; const d = r.row = el('details'), s = el('summary'), [word, tone] = outcome(r); s.append(el('b', '', money(r.c.amount)), el('span', 'tag ' + tone, word), el('small', '', `Model A ${pct(r.a)}, Model B ${pct(r.b)}`)); d.append(s);
    if (r.fa || r.fb) { const why = el('div', 'why'); d.append(why); d.addEventListener('toggle', () => { if (d.open && !why.firstChild) explain(r, why); }); }
    d.append(el('p', '', 'How far this card sits from a typical normal one, on the six features most linked to fraud:'));
    for (const g of D.SIGNALS) { const v = r.c.features[g.i], w = Math.min(100, Math.abs(v - D.NORMAL_V[g.i - 1]) / 16 * 100), row = el('div', 'far'), bar = el('i'); bar.style.width = w + '%'; const track = el('span', 'track'); track.append(bar); row.append(el('span', '', 'V' + g.i), track, el('span', '', v.toFixed(1))); d.append(row); }
    return d;
  }));
}
const list = a => a.length < 2 ? a.join('') : a.slice(0, -1).join(', ') + ' and ' + a.at(-1);
async function explain(r, box) {
  box.append(el('p', '', 'Working out why…')); const out = [];
  for (const [k, hit, name] of [['a', r.fa, 'Model A'], ['b', r.fb, 'Model B']]) { if (!hit) { out.push(el('p', '', `${name} approved this card.`)); continue; } const w = await D.whatWouldClear(r.c.features, k, r.cut); out.push(el('p', '', w ? `${name} would approve this card if ${list(w.names)} ${w.names.length > 1 ? 'were' : 'was'} normal. Its score would drop from ${pct(r[k])} to ${pct(w.score)}.` : `${name} saw many unusual features at once. Setting eight of them back to normal still does not clear it.`)); }
  box.replaceChildren(...out);
}
$('why').onclick = e => { if ($('p-log').hidden || $('panel').hidden) openPanel('log', e.currentTarget); const d = $('rows-log').firstChild; if (d) d.open = true; };
$('more').onclick = () => { const v = $('tools').classList.toggle('open'); $('more').setAttribute('aria-expanded', v); };
$('reset').onclick = () => { log = []; tally = nil(); showLog(); };

// ---------- comparison sheet and sound
function openSheet() { closePanel(); $('sheet').showModal(); $('sheet').scrollTop = 0; bank?.pause(true); }
$('go-all').onclick = () => { stopQueue(); openSheet(); }; $('sheet-close').onclick = () => $('sheet').close(); $('sheet').onclose = () => bank?.pause(false);
$('sheet').onclick = e => { if (e.target === $('sheet')) $('sheet').close(); };
$('snd').onclick = () => { audio.setOn(!audio.isOn()); audio.unlock(); $('snd').textContent = audio.isOn() ? 'Sound on' : 'Sound off'; $('snd').setAttribute('aria-pressed', audio.isOn()); };

$('n-vault').textContent = `Counted on the untouched test set: ${D.META.test_rows.toLocaleString('en-US')} transactions, ${D.FRAUDS} frauds, cut-off ${D.META.threshold.toFixed(2)}. Which locker is which fraud is illustrative.`;
showBuild(); showCut(); showLog();

try {
  bank = await import('./bank.js'); Object.assign(bank.hooks, {verdict: record, sound: audio.sound, room, lost, turned: () => $('turn').classList.add('off')}); audio.rain(!matchMedia('(prefers-reduced-motion:reduce)').matches); bank.setCut(cut);
  $('load').style.opacity = 0; setTimeout(() => $('load').remove(), 800);
} catch (err) {
  console.error(err); $('loadt').textContent = 'The 3D bank could not open on this device. The full comparison still works.'; $('loadi').remove(); const b = el('button', '', 'See the full comparison'); b.onclick = openSheet; $('load').append(b);
}
