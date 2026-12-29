// The street in front of the bank: wet road, passing cars and light rain. Drawn only while the entrance is in view.
import * as THREE from 'three';

const GROUND = -.6, KERB = 7.2, ROAD = [7.3, 24], FAR = 27, UNIT = 4.6; // metres; z grows away from the bank
const LANES = [{z: 13.2, dir: 1}, {z: 9.6, dir: -1}];
const LAMP = {x: 7.4, y: 3.37, z: 6};
const EDGE = 43, STOP = 4.6, RAIN = 1500, DROPS = 150;

const canvas = (w, h, draw) => { const c = document.createElement('canvas'); c.width = w; c.height = h; draw(c.getContext('2d'), w, h); return c; };
const seeded = s => () => (s = (s * 16807) % 2147483647) / 2147483647;

/** Asphalt with worn wheel tracks and puddles. Alpha is how much stone hides the mirror below, so puddles reflect most. */
function asphalt() {
  const rnd = seeded(77), c = canvas(1024, 1024, (x, n) => {
    const im = x.createImageData(n, n), d = im.data; for (let i = 0; i < d.length; i += 4) { const v = 20 + rnd() * 18 + (rnd() < .02 ? 26 : 0); d[i] = v; d[i + 1] = v * 1.02; d[i + 2] = v * 1.08; d[i + 3] = 205; } x.putImageData(im, 0, 0);
    x.globalCompositeOperation = 'destination-out';
    for (let i = 0; i < 26; i++) { const X = rnd() * n, Y = rnd() * n, r = 24 + rnd() * 80; for (const dx of [-n, 0, n]) { x.save(); x.translate(X + dx, Y); x.scale(1.7, .55); const g = x.createRadialGradient(0, 0, r * .2, 0, 0, r); g.addColorStop(0, 'rgba(0,0,0,.6)'); g.addColorStop(.7, 'rgba(0,0,0,.4)'); g.addColorStop(1, 'rgba(0,0,0,0)'); x.fillStyle = g; x.beginPath(); x.arc(0, 0, r, 0, 7); x.fill(); x.restore(); } }
    x.globalCompositeOperation = 'source-over'; const row = z => (z - ROAD[0]) / (ROAD[1] - ROAD[0]) * n; x.fillStyle = 'rgba(190,186,172,.62)'; x.fillRect(0, row(11.33), n * .42, n * .006); x.fillRect(0, row(7.75), n, n * .006); x.fillRect(0, row(22.9), n, n * .006);
  });
  const t = new THREE.CanvasTexture(c); t.wrapS = THREE.RepeatWrapping; t.repeat.set(10, 1); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t;
}
/** A dark town house with a few lit windows, so the street does not end at the bank's walls. */
function houseFront(seed, shops) {
  const rnd = seeded(seed), pic = glow => { const r = seeded(seed + 5); return canvas(1024, 512, (x, w, h) => {
    x.fillStyle = glow ? '#000' : '#4a4640'; x.fillRect(0, 0, w, h); if (!glow) { for (let i = 0; i < 2600; i++) { x.fillStyle = `rgba(${rnd() < .5 ? '0,0,0' : '255,240,210'},.05)`; x.fillRect(rnd() * w, rnd() * h, 6 + rnd() * 30, 2 + rnd() * 8); } x.fillStyle = '#5d584f'; for (const y of [6, 190, 352]) x.fillRect(0, y, w, 12); }
    for (let f = 0; f < (shops ? 2 : 3); f++) for (let i = 0; i < 9; i++) { const X = 36 + i * 111, Y = 48 + f * 160, W = 54, H = f === 2 ? 104 : 112, lit = r() < .4, warm = r(); if (!glow) { x.fillStyle = '#6d675c'; x.fillRect(X - 7, Y - 8, W + 14, H + 15); x.fillStyle = '#0c1018'; x.fillRect(X, Y, W, H); } if (glow && lit) { const g = x.createLinearGradient(0, Y, 0, Y + H); g.addColorStop(0, warm < .8 ? '#ffd79a' : '#dfe6ee'); g.addColorStop(1, warm < .8 ? '#b9722c' : '#76818f'); x.fillStyle = g; x.fillRect(X, Y, W, H); } x.fillStyle = glow ? '#000' : '#3a352e'; x.fillRect(X + W / 2 - 2, Y, 4, H); x.fillRect(X, Y + H * .4, W, 4); }
    if (shops) for (let i = 0; i < 5; i++) { const X = 14 + i * 203, on = r() < .75, hue = ['#ffd9a0', '#ffe9c8', '#f7c98a', '#dfeaf2'][r() * 4 | 0], sign = ['#5a1620', '#14382c', '#1d2f52', '#5b4316'][r() * 4 | 0]; // shop fronts: awning, window, door
      if (!glow) { x.fillStyle = '#2a2520'; x.fillRect(X, 372, 184, 140); x.fillStyle = sign; x.fillRect(X, 372, 184, 26); x.fillStyle = '#0c1018'; x.fillRect(X + 10, 406, 112, 82); x.fillRect(X + 134, 406, 40, 106); }
      else if (on) { const g = x.createLinearGradient(0, 400, 0, 490); g.addColorStop(0, hue); g.addColorStop(1, '#8a5a2a'); x.fillStyle = g; x.fillRect(X + 10, 406, 112, 82); x.globalAlpha = .55; x.fillRect(X + 134, 406, 40, 76); x.globalAlpha = 1; x.fillStyle = '#1a120a'; for (let k = 0; k < 7; k++) { const h = 12 + r() * 30; x.fillRect(X + 16 + k * 15, 488 - h, 9, h); } x.fillRect(X + 65, 406, 3, 82); }
    }
  }); };
  const tex = c => { const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 4; return t; };
  const c = pic(false), x = c.getContext('2d'); x.globalCompositeOperation = 'multiply'; const g = x.createLinearGradient(0, 0, 0, 512); g.addColorStop(0, '#8b95a8'); g.addColorStop(1, '#b8ab98'); x.fillStyle = g; x.fillRect(0, 0, 1024, 512); x.globalCompositeOperation = 'lighter'; x.drawImage(pic(true), 0, 0); return new THREE.MeshBasicMaterial({map: tex(c)}); // light is painted in: cheap to draw and quick to start
}
const soft = (w, h, draw) => new THREE.CanvasTexture(canvas(w, h, draw));
const glowTex = () => soft(64, 64, (x, n) => { const g = x.createRadialGradient(32, 32, 0, 32, 32, 32); g.addColorStop(0, '#fff'); for (const [r, a] of [[.08, .8], [.16, .34], [.3, .13], [.5, .045], [.75, .012], [1, 0]]) g.addColorStop(r, `rgba(255,255,255,${a})`); x.fillStyle = g; x.fillRect(0, 0, n, n); });
const beamTex = () => soft(256, 128, (x, w, h) => { const im = x.createImageData(w, h); for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) { const u = i / w, v = Math.abs(j / h - .5) * 2, width = .3 + u * .7, a = Math.max(0, 1 - (v / width) ** 2) * Math.min(1, u * 9) * (1 - u) ** 1.7, k = (j * w + i) * 4; im.data[k] = im.data[k + 1] = im.data[k + 2] = 255; im.data[k + 3] = a * 255; } x.putImageData(im, 0, 0); });

export function makeStreet(scene, {calm, env}) {
  const g = new THREE.Group(); scene.add(g);
  const add = (geo, mat, x, y, z, order = 0) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); m.renderOrder = order; g.add(m); return m; };
  add(new THREE.PlaneGeometry(90, ROAD[1] - ROAD[0]).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({map: asphalt(), transparent: true}), 0, GROUND - .012, (ROAD[0] + ROAD[1]) / 2, 1);
  const stone = new THREE.MeshBasicMaterial({color: 0x24211d}); add(new THREE.BoxGeometry(90, .1, .3), stone, 0, GROUND - .03, KERB);
  for (const s of [-1, 1]) { add(new THREE.PlaneGeometry(32, 13), houseFront(s > 0 ? 31 : 52), s * 30.05, GROUND + 6.5, .1); add(new THREE.PlaneGeometry(32, 7.2).rotateX(-Math.PI / 2), stone, s * 30, GROUND, 3.6); }

  // the other side of the street, for visitors who turn around
  add(new THREE.BoxGeometry(92, .12, .3), stone, 0, GROUND - .01, ROAD[1]); add(new THREE.PlaneGeometry(92, FAR - ROAD[1]).rotateX(-Math.PI / 2), stone, 0, GROUND + .05, (FAR + ROAD[1]) / 2);
  [71, 93, 118].forEach((s, i) => { add(new THREE.PlaneGeometry(31, 12.6), houseFront(s, true), (i - 1) * 31, GROUND + 6.3, FAR).rotation.y = Math.PI; });
  // rain mist closes both ends of the street; cars come out of it
  for (const s of [-1, 1]) for (const [x, o] of [[31, .3], [35, .45], [39, .65], [42, 1]]) { const m = add(new THREE.PlaneGeometry(FAR + 1, 24), new THREE.MeshBasicMaterial({color: 0x232a33, transparent: true, opacity: o, depthWrite: false}), s * x, GROUND + 11, FAR / 2, 5); m.rotation.y = -s * Math.PI / 2; }

  // round glass over the two lamp posts, with a halo in the wet air
  const halo = glowTex(); for (const s of [-1, 1]) { add(new THREE.SphereGeometry(.285, 24, 16), new THREE.MeshBasicMaterial({color: new THREE.Color(0xffd9a0).multiplyScalar(1.5)}), s * LAMP.x, LAMP.y, LAMP.z); const h = new THREE.Sprite(new THREE.SpriteMaterial({map: halo, color: 0xffc27a, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false})); h.scale.setScalar(3.4); h.position.set(s * LAMP.x, LAMP.y, LAMP.z).lerp(new THREE.Vector3(0, 1, 17.6), .035); h.renderOrder = 4; g.add(h); }

  // ---------- cars
  const lampTex = glowTex(), beam = beamTex(), shade = soft(64, 64, (x, n) => { const g = x.createRadialGradient(32, 32, 8, 32, 32, 32); g.addColorStop(0, '#fff'); g.addColorStop(1, 'rgba(255,255,255,0)'); x.fillStyle = g; x.fillRect(0, 0, n, n); }), cars = [];
  const lit = (map, color, opacity) => new THREE.MeshBasicMaterial({map, color, opacity, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false});
  const flare = (car, color, size, x, y, z) => { const s = new THREE.Sprite(new THREE.SpriteMaterial({map: lampTex, color, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false})); s.scale.setScalar(size); s.position.set(x, y, z); s.renderOrder = 4; car.add(s); return s; };
  function dress(o, paint) { // o faces +x, 1 unit = 4.6 m
    const car = new THREE.Group(), body = new THREE.Group(); o.scale.setScalar(UNIT); o.position.set(0, 0, 0); body.add(o); car.add(body); const box = new THREE.Box3().setFromObject(o), wheels = []; let optics;
    o.traverse(m => { if (/wheel[FR]$/.test(m.name)) wheels.push(m); if (!m.isMesh) return; const n = m.material.name;
      if (n.endsWith('_paint')) { const M = m.material = new THREE.MeshPhysicalMaterial({map: m.material.map, color: paint || 0xffffff, metalness: .3, roughness: .4, clearcoat: 1, clearcoatRoughness: .06, envMap: env(), envMapIntensity: 2.6});
        if (paint) { M.onBeforeCompile = s => { s.fragmentShader = s.fragmentShader.replace('#include <map_fragment>', 'vec4 tx = texture2D(map, vMapUv); diffuseColor.rgb = tx.rgb * mix(vec3(1.), diffuse, tx.a); diffuseColor.a = 1.;'); }; M.customProgramCacheKey = () => 'carpaint'; } }
      else if (n === 'car_glass') m.material = new THREE.MeshStandardMaterial({color: 0x05070a, roughness: .05, metalness: .2, envMap: env(), envMapIntensity: 2});
      else { m.material = m.material.clone(); m.material.envMap = env(); if (n.endsWith('_optics')) { optics = m.material; optics.emissive.set(0xffffff); optics.emissiveMap = optics.map; optics.emissiveIntensity = .7; } }
    });
    const f = box.max.x, b = box.min.x, w = box.max.z * .72, tail = [];
    for (const s of [-1, 1]) { flare(body, new THREE.Color(0xffe9c4).multiplyScalar(2.6), 1.15, f - .12, .68, s * w); tail.push(flare(body, 0xff1c0c, .6, b + .06, .78, s * w)); }
    const flat = (geo, m, x) => { const d = new THREE.Mesh(geo.rotateX(-Math.PI / 2), m); d.position.set(x, .012, 0); d.renderOrder = 3; car.add(d); return d; };
    flat(new THREE.PlaneGeometry(8.5, 4.6), lit(beam, 0xffd9a0, .2), f + 4.1); const red = flat(new THREE.PlaneGeometry(3.4, 2.6), lit(lampTex, 0xff2a14, .5), b - .9);
    const under = flat(new THREE.PlaneGeometry(f - b + .9, 2.7), new THREE.MeshBasicMaterial({map: shade, color: 0, transparent: true, opacity: .8, depthWrite: false}), 0); under.renderOrder = 2;
    car.visible = false; g.add(car); cars.push({o: car, body, wheels, tail, red, front: f, back: -b, v: 0, lane: null, spin: UNIT * .0705});
  }
  const lanes = LANES.map((l, i) => ({...l, next: 1.2 + i * 2.6}));
  function drive(dt, hold) {
    for (const l of lanes) if (api.ready && (l.next -= dt) < 0 && !hold) {
      const free = cars.filter(c => !c.lane), last = cars.some(c => c.lane === l && c.o.position.x * l.dir < -EDGE + 14); if (!free.length || last) { l.next = 1; continue; }
      const c = free[Math.random() * free.length | 0]; c.lane = l; c.cruise = 7.5 + Math.random() * 3; c.v = c.cruise; c.swish = false; c.o.position.set(-l.dir * EDGE, GROUND, l.z); c.o.rotation.y = l.dir > 0 ? 0 : Math.PI; c.o.visible = true; l.next = 5 + Math.random() * 6;
    }
    for (const c of cars) { if (!c.lane) continue; const l = c.lane, s = c.o.position.x * l.dir; let room = 1e3; // free road ahead
      if (hold && s + c.front < -STOP + 2.3) room = -STOP + 2.3 - s - c.front; for (const d of cars) if (d !== c && d.lane === l) { const gap = d.o.position.x * l.dir - d.back - s - c.front - 2; if (d.o.position.x * l.dir > s) room = Math.min(room, gap); }
      const want = Math.min(c.cruise, Math.sqrt(2 * 5 * Math.max(0, room))), a = THREE.MathUtils.clamp((want - c.v) / Math.max(dt, .001), -8, 2.4); c.v = Math.max(0, c.v + a * dt); c.o.position.x += l.dir * c.v * dt;
      for (const w of c.wheels) w.rotation.z -= c.v * dt / (c.spin * 4.6 / UNIT);
      const slow = a < -1 || c.v < .2, k = Math.min(1, dt * 8); c.body.rotation.z += ((THREE.MathUtils.clamp(-a, -3, 6) * -.0035) - c.body.rotation.z) * k; for (const t of c.tail) t.scale.setScalar(t.scale.x + ((slow ? 1.15 : .6) - t.scale.x) * k); c.red.material.opacity += ((slow ? .85 : .4) - c.red.material.opacity) * k;
      if (!c.swish && c.o.position.x * l.dir > -9) { c.swish = true; api.pass(); } if (s > EDGE) { c.lane = null; c.o.visible = false; }
    }
  }

  // ---------- rain: one draw call for the drops, one for the rings they leave
  const time = {value: 0}, rnd = seeded(9);
  const seeds = n => { const a = new Float32Array(n * 4); for (let i = 0; i < a.length; i++) a[i] = rnd(); return new THREE.InstancedBufferAttribute(a, 4); };
  const many = (n, vertexShader, fragmentShader) => { const q = new THREE.PlaneGeometry(1, 1), i = new THREE.InstancedBufferGeometry(); i.index = q.index; i.setAttribute('position', q.attributes.position); i.setAttribute('uv', q.attributes.uv); i.setAttribute('seed', seeds(n)); i.instanceCount = n;
    const m = new THREE.Mesh(i, new THREE.ShaderMaterial({uniforms: {time}, vertexShader, fragmentShader, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide})); m.frustumCulled = false; m.renderOrder = 6; m.layers.set(1); g.add(m); return m; };
  const rain = many(RAIN, `attribute vec4 seed; uniform float time; varying vec2 vUv; varying float vA;
void main() { vUv = uv; float sp = 7.5 + seed.w * 2.5, y = 9. - mod(seed.y * 10. + time * sp, 9.6); vec3 p = vec3((seed.x - .5) * 34. + (9. - y) * .07, y, 3.4 + seed.z * 22.4); vec3 to = cameraPosition - p; float d = length(to.xz); vec3 side = normalize(vec3(to.z, 0., -to.x));
p += side * position.x * max(.007, d * .0029 / projectionMatrix[1][1]) + vec3(-.07, 1., 0.) * position.y * (.3 + seed.w * .22); vA = smoothstep(.7, 2.2, d) * (.5 + .5 * seed.x); gl_Position = projectionMatrix * viewMatrix * vec4(p, 1.); }`,
  `varying vec2 vUv; varying float vA; void main() { float a = clamp(1. - abs(vUv.x - .5) * 2., 0., 1.) * smoothstep(0., .25, vUv.y) * smoothstep(1., .5, vUv.y); gl_FragColor = vec4(vec3(.62, .66, .74) * a * vA * .3, 1.); }`);
  const rings = many(DROPS, `attribute vec4 seed; uniform float time; varying vec2 vUv; varying float vT;
float h(float n) { return fract(sin(n) * 43758.5); }
void main() { vUv = uv; float t = time * (1.5 + seed.w) + seed.y * 9., k = floor(t); vT = t - k; vec3 p = vec3((h(k * 1.7 + seed.x * 91.) - .5) * 24., ${(GROUND + .012).toFixed(3)}, 3.6 + h(k * 2.3 + seed.z * 57.) * 12.); p.xz += position.xy * (.05 + vT * .2); gl_Position = projectionMatrix * viewMatrix * vec4(p, 1.); }`,
  `varying vec2 vUv; varying float vT; void main() { float d = length(vUv - .5) * 2., a = smoothstep(.55, .8, d) * smoothstep(1., .85, d) * (1. - vT); gl_FragColor = vec4(vec3(.6, .64, .7) * a * .5, 1.); }`);
  rain.visible = rings.visible = !calm;

  const api = {group: g, ready: false, pass() {}, cars,
    addCars(root) { if (calm) return; const get = n => root.getObjectByName(n); for (const [n, c] of [['sedan', 0x27457a], ['suv', 0x7d858c], ['taxi', 0], ['hatch', 0x6d1420]]) { const o = get(n); if (o) dress(o, c); } },
    density(k) { rain.geometry.instanceCount = RAIN * k | 0; rings.geometry.instanceCount = DROPS * k | 0; },
    tick(dt, visible, hold) { g.visible = visible; if (!visible || calm) return; time.value = (time.value + dt) % 3600; drive(dt, hold); }};
  return api;
}
