// Bank sounds and voices, synthesised in the browser (no audio files).
let ctx = null, on = true, last = null;
export const isOn = () => on;
export function setOn(v) { on = v; if (!v) { window.speechSynthesis?.cancel(); last?.gain.setTargetAtTime(0, ctx.currentTime, .02); } rain(raining); }
/** Browsers only allow sound after a click, so call this from click handlers. */
export function unlock() { const C = window.AudioContext || window.webkitAudioContext; if (!C) return; ctx ??= new C(); if (ctx.state === 'suspended') ctx.resume().catch(() => {}); rain(raining); }

function tone(out, f, at, len, vol = .1, type = 'sine', f2 = f) {
  const o = ctx.createOscillator(), g = ctx.createGain(), t = ctx.currentTime + at; o.type = type; o.frequency.setValueAtTime(f, t); o.frequency.exponentialRampToValueAtTime(f2, t + len);
  g.gain.setValueAtTime(.0001, t); g.gain.exponentialRampToValueAtTime(vol, t + .012); g.gain.exponentialRampToValueAtTime(.0001, t + len); o.connect(g).connect(out); o.start(t); o.stop(t + len + .05);
}
// Rain and passing cars are filtered noise.
let hiss = null, rainGain = null, raining = false;
function noise(freq, type, q = .5) { if (!hiss) { hiss = ctx.createBuffer(1, ctx.sampleRate * 3, ctx.sampleRate); const d = hiss.getChannelData(0); for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1; } const s = ctx.createBufferSource(), f = ctx.createBiquadFilter(), g = ctx.createGain(); s.buffer = hiss; s.loop = true; f.type = type; f.frequency.value = freq; f.Q.value = q; g.gain.value = .0001; s.connect(f).connect(g); s.start(); return {s, f, g}; }
/** Soft rain while the visitor is outside. */
export function rain(v) { raining = v; if (!ctx || (!rainGain && !(v && on))) return; if (!rainGain) { rainGain = noise(2600, 'bandpass', .4).g; rainGain.connect(ctx.destination); } rainGain.gain.setTargetAtTime(v && on ? .035 : 0, ctx.currentTime, .5); }
function swish(o) { const n = noise(420, 'bandpass', .6), t = ctx.currentTime; n.g.connect(o); n.g.gain.setValueAtTime(.0001, t); n.g.gain.exponentialRampToValueAtTime(.16, t + 1); n.g.gain.exponentialRampToValueAtTime(.0001, t + 2.8); n.f.frequency.linearRampToValueAtTime(900, t + 1); n.f.frequency.linearRampToValueAtTime(300, t + 2.8); n.s.stop(t + 2.9); }

const SOUNDS = {
  car: swish,
  scan: o => { tone(o, 880, 0, .12, .08); tone(o, 1320, .1, .5, .05); },
  ok: o => [523, 659, 784].forEach((f, i) => tone(o, f, i * .09, .5, .07)),
  split: o => { tone(o, 440, 0, .45, .07, 'triangle'); tone(o, 466, .02, .45, .07, 'triangle'); tone(o, 370, .4, .6, .07, 'triangle'); },
  alarm: o => { for (let i = 0; i < 7; i++) { tone(o, 780, i * .5, .24, .07, 'square', 760); tone(o, 590, i * .5 + .25, .24, .07, 'square', 575); } },
  caught: o => { tone(o, 150, 0, .35, .16, 'triangle', 70); tone(o, 2100, .05, .1, .04, 'square', 1700); tone(o, 2100, .2, .1, .04, 'square', 1700); },
  missed: o => { tone(o, 220, 0, 1.4, .14, 'triangle', 98); tone(o, 233, .05, 1.4, .1, 'triangle', 104); },
  door: o => { tone(o, 110, 0, .5, .12, 'sine', 62); tone(o, 1900, .02, .07, .02, 'triangle'); },
};
const LINES = {ok: 'Approved, here is your cash.', split: 'Please go to the manager office for review.', alarm: 'Fraud at the counter! Security dispatched.', caught: 'Stop right there!'};

export function sound(name) {
  if (!on || !ctx || !SOUNDS[name]) return;
  last = ctx.createGain(); last.connect(ctx.destination); SOUNDS[name](last);
  const line = LINES[name], synth = window.speechSynthesis; if (!line || !synth) return;
  synth.cancel(); setTimeout(() => { if (!on) return; const u = new SpeechSynthesisUtterance(line), en = synth.getVoices().filter(v => v.lang.toLowerCase().startsWith('en')); u.voice = en.find(v => /david|mark|george|daniel|guy/i.test(v.name)) || en[0] || null; u.rate = 1.1; u.pitch = name === 'alarm' ? .84 : 1; u.volume = .85; synth.speak(u); }, name === 'alarm' ? 700 : 60);
}

// Silence while the tab is in the background.
document.addEventListener('visibilitychange', () => { if (!ctx) return; if (document.hidden) { window.speechSynthesis?.cancel(); ctx.suspend(); } else if (on) ctx.resume().catch(() => {}); });
