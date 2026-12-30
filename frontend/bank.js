// The 3D bank: rooms, people, gauges, camera and the scene each customer plays out.
// Coordinates: P(x, depth into bank, height) -> three.js
import * as THREE from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {clone} from 'three/addons/utils/SkeletonUtils.js';
import {Reflector} from 'three/addons/objects/Reflector.js';
import {EffectComposer} from 'three/addons/postprocessing/EffectComposer.js';
import {RenderPass} from 'three/addons/postprocessing/RenderPass.js';
import {UnrealBloomPass} from 'three/addons/postprocessing/UnrealBloomPass.js';
import {OutputPass} from 'three/addons/postprocessing/OutputPass.js';
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js';
import {RGBELoader} from 'three/addons/loaders/RGBELoader.js';
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';
import {makeStreet} from './street.js';
import {MODEL_A, MODEL_B, MODEL_C, BASE_A, BASE_B, DEFAULT_CUTS, FRAUDS, money, pct} from './data.js';

export const hooks = {verdict() {}, sound() {}, room() {}, lost() {}, turned() {}};

const $ = id => document.getElementById(id), P = (x, y, z) => new THREE.Vector3(x, z, -y);
const calm = matchMedia('(prefers-reduced-motion:reduce)').matches;

const LM = {lob: 9.0, flo: 2.008, vau: 9.0, vfl: 1.126, ext: 9.0, efl: 1.0}; // light-map scales

let cutA = DEFAULT_CUTS.model_a, cutB = DEFAULT_CUTS.model_b, cutC = DEFAULT_CUTS.model_c;
const view = $('view'), scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(42, 1, .05, 90);
const R = new THREE.WebGLRenderer({antialias: false, powerPreference: 'high-performance'});
R.setPixelRatio(Math.min(devicePixelRatio, 1.75)); R.toneMapping = THREE.ACESFilmicToneMapping; R.toneMappingExposure = 1.0;
R.shadowMap.enabled = true; R.shadowMap.type = THREE.PCFSoftShadowMap; view.append(R.domElement);
scene.background = new THREE.Color(0x0b1424);
const nightSky = new RGBELoader().loadAsync('./bank/night.hdr').then(t => { t.mapping = THREE.EquirectangularReflectionMapping; return t; }, () => null); // real HDR photograph of a night sky

// ---------- loading
const mgr = new THREE.LoadingManager(); 
const gl = new GLTFLoader(mgr), tl = new THREE.TextureLoader(mgr);
gl.register(p => { p.textureLoader = new THREE.TextureLoader(mgr); return {name: 'plain-images'}; });
let got = 0; const model = async n => { const g = await gl.loadAsync(`./bank/${n}.glb`); $('loadb').style.width = 100 * ++got / 9 + '%'; return g; };
const pend = [], ld = u => { let t; pend.push(new Promise((ok, no) => { t = tl.load(u, ok, undefined, no); })); return t; };
const tex = n => { const t = ld(`./bank/${n}.jpg`); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t; };
const lightmap = n => { const t = ld(`./bank/lm_${n}.jpg`); t.flipY = false; t.channel = 1; t.colorSpace = THREE.SRGBColorSpace; return t; };
const [bankG, moves, ...folk] = await Promise.all([model('bank'), fetch('./bank/moves.json').then(r => r.json()),
  ...['teller', 'guard', 'f5', 'm13', 'm3', 'f9', 'teller2', 'teller3'].map(n => model(n)),
  document.fonts.load('40px Marcellus'), document.fonts.load('600 40px Figtree')]);

// ---------- baked-light materials
const T = {cream: tex('cream'), green: tex('green'), wood: tex('wood'), lime: tex('lime'), cobble: tex('cobble')};
const tint = {lob: {value: new THREE.Color(1, 1, 1)}, vau: {value: new THREE.Color(1, 1, 1)}, ext: {value: new THREE.Color(1, 1, 1)}};
tint.flo = tint.lob; tint.vfl = tint.vau; tint.efl = tint.ext;
const LOOK = {cream: ['cream', '#fff', .32, 0], floor: ['cream', '#efe8dc', .22, 0], green: ['green', '#fff', .16, 0], wood: ['wood', '#fff', .34, 0], lime: ['lime', '#fff', .85, 0], cobble: ['cobble', '#fff', .5, 0],
  plaster: [null, '#ddd0b6', .9, 0], brass: [null, '#c9954a', .24, 1], steel: [null, '#9aa0a6', .3, 1], dark: [null, '#0a0a0c', .7, 0], velvet: [null, '#6b0d16', .85, 0],
  sky: [null, '#fff', 1, 0, '#fff3dc', 2.6], warm: [null, '#fff', 1, 0, '#ffc27a', 4.5], strip: [null, '#fff', 1, 0, '#e6f1ff', 4]};
const baked = [], floors = [];
/** Greyscale polish map: soft smudges and hairline scratches. Multiplies roughness. */
const polish = (() => { const n = 256, c = document.createElement('canvas'); c.width = c.height = n; const x = c.getContext('2d'); let q = 11; const rnd = () => (q = (q * 16807) % 2147483647) / 2147483647; x.fillStyle = '#b4b4b4'; x.fillRect(0, 0, n, n);
  for (let i = 0; i < 70; i++) { const X = rnd() * n, Y = rnd() * n, a = 14 + rnd() * 46, v = rnd() < .5 ? 255 : 110; for (const dx of [-n, 0, n]) for (const dy of [-n, 0, n]) { const g = x.createRadialGradient(X + dx, Y + dy, 0, X + dx, Y + dy, a); g.addColorStop(0, `rgba(${v},${v},${v},.16)`); g.addColorStop(1, `rgba(${v},${v},${v},0)`); x.fillStyle = g; x.fillRect(X + dx - a, Y + dy - a, a * 2, a * 2); } }
  x.lineWidth = .6; for (let i = 0; i < 90; i++) { x.strokeStyle = `rgba(255,255,255,${.08 + rnd() * .16})`; const X = rnd() * n, Y = rnd() * n, a = rnd() * 6.28, l = 8 + rnd() * 30; x.beginPath(); x.moveTo(X, Y); x.lineTo(X + Math.cos(a) * l, Y + Math.sin(a) * l); x.stroke(); }
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 4; return t; })();
const COATED = {green: [.55, .16], wood: [.6, .2]}; // clear coat: [strength, roughness]
function mat(name, g, lm) {
  const [t, c, r, m, e, ei] = LOOK[name] || LOOK.plaster;
  const coat = g === 'lob' && COATED[name], M = coat ? new THREE.MeshPhysicalMaterial({color: c, roughness: .42, metalness: 0, map: T[t], clearcoat: coat[0], clearcoatRoughness: coat[1]}) : new THREE.MeshStandardMaterial({color: c, roughness: r, metalness: m, map: t ? T[t] : null}); if (t && !coat && name !== 'lime') { M.roughnessMap = polish; M.roughness = r * 1.3; }
  if (e) { M.emissive.set(e); M.emissiveIntensity = ei; M.color.set(0); if (g === 'ext' && name === 'warm') M.emissiveIntensity = 1.25; return M; }
  M.lightMap = lm; M.lightMapIntensity = Math.PI * LM[g];
  const isFloor = ['flo', 'vfl', 'efl'].includes(g);
  if (isFloor) { M.transparent = true; }
  M.onBeforeCompile = s => {
    s.uniforms.uTint = tint[g];
    s.fragmentShader = 'uniform vec3 uTint;\n' + s.fragmentShader
      .replace('#include <lights_fragment_maps>', THREE.ShaderChunk.lights_fragment_maps
        .replace('iblIrradiance += getIBLIrradiance( geometryNormal );', '')
        .replace('lightMapTexel.rgb * lightMapIntensity', 'lightMapTexel.rgb * lightMapIntensity * uTint')
        .replace('radiance += getIBLRadiance( geometryViewDir, geometryNormal, material.roughness );', 'radiance += getIBLRadiance( geometryViewDir, geometryNormal, material.roughness ) * uTint' + (m ? '' : ' * .5') + ';').replace('clearcoatRadiance += getIBLRadiance( geometryViewDir, geometryClearcoatNormal, material.clearcoatRoughness );', 'clearcoatRadiance += getIBLRadiance( geometryViewDir, geometryClearcoatNormal, material.clearcoatRoughness ) * uTint * .6;'))
      .replace('#include <opaque_fragment>', (isFloor ? `float fr=1.-saturate(dot(normalize(normal),normalize(vViewPosition)));diffuseColor.a=mix(${g === 'efl' ? '.93,.45' : '.95,.52'},fr*fr);\n` : '') + '#include <opaque_fragment>');
  };
  M.customProgramCacheKey = () => (isFloor ? g === 'efl' ? 'out' : 'in' : 'wall') + (m ? 'metal' : '') + (coat ? 'coat' : ''); // one shader per look, not per material: much faster start
  baked.push([M, g]); return M;
}
const cache = {}, groups = {};
bankG.scene.traverse(o => {
  if (!o.isMesh) return;
  let g = o.name.slice(0, 3); if (!LM[g]) g = o.parent.name.slice(0, 3);
  const n = o.material.name.split('.')[0]; cache['L' + g] ??= lightmap(g);
  o.material = cache[g + n] ??= mat(n, g, cache['L' + g]); o.geometry.attributes.uv1 && (o.geometry.attributes.uv2 = o.geometry.attributes.uv1);
  o.receiveShadow = false; (groups[g] ??= []).push(o); if ((g === 'flo' || g === 'vfl' || g === 'efl')) o.renderOrder = 1;
});
scene.add(bankG.scene);
const zone = (gs, on) => gs.forEach(g => (groups[g] || []).forEach(o => o.visible = on));

// ---------- mirror floors under translucent stone
const POLISHED = {name: 'PolishedStone', uniforms: {color: {value: null}, tDiffuse: {value: null}, textureMatrix: {value: null}}, vertexShader: Reflector.ReflectorShader.vertexShader, fragmentShader: `uniform vec3 color; uniform sampler2D tDiffuse; varying vec4 vUv;
void main() { vec2 p = vUv.xy / vUv.w, o = vec2(.0016, .0042); vec3 c = texture2D(tDiffuse, p).rgb * .28; c += (texture2D(tDiffuse, p + o * vec2(1., .5)).rgb + texture2D(tDiffuse, p + o * vec2(-1., -.5)).rgb + texture2D(tDiffuse, p + o * vec2(-.5, 1.)).rgb + texture2D(tDiffuse, p + o * vec2(.5, -1.)).rgb) * .18;
gl_FragColor = vec4(c * color * 1.35, 1.);
#include <tonemapping_fragment>
#include <colorspace_fragment>
}`};
function mirror(w, d, y0, h) { const m = new Reflector(new THREE.PlaneGeometry(w, d), {textureWidth: 640, textureHeight: 400, color: 0xb8b8b8, multisample: 0, shader: POLISHED}); m.rotation.x = -Math.PI / 2; m.position.copy(P(0, y0 + d / 2, h)); scene.add(m);
  const draw = m.onBeforeRender; m.every = 2; let n = 0; m.onBeforeRender = (...a) => { if (n++ % m.every === 0) draw.apply(m, a); }; return m; }
const mirIn = mirror(14, 32, .4, -.012), mirOut = mirror(60, 26, -28, -.63);
const street = makeStreet(scene, {calm, env: () => envs.ext}); street.pass = () => { if (room_ === 'ext') hooks.sound('car'); }; cam.layers.enable(1); // rain is on layer 1, so the mirrors skip it
R.localClippingEnabled = true; Object.entries(cache).forEach(([k, m]) => { if (k.startsWith('efl')) m.clippingPlanes = [new THREE.Plane(new THREE.Vector3(0, 0, -1), 7.1)]; }); // paving ends at the kerb
const shadowFloor = new THREE.Mesh(new THREE.PlaneGeometry(14, 19.4), new THREE.ShadowMaterial({opacity: .5})); shadowFloor.rotation.x = -Math.PI / 2; shadowFloor.position.copy(P(0, 10.2, .008)); shadowFloor.receiveShadow = true; shadowFloor.renderOrder = 2; scene.add(shadowFloor);

// ---------- live lights (people, gauges, alarms)
const key = new THREE.SpotLight(0xffe6c4, 110, 16, .62, .7, 2); key.position.copy(P(1.6, 9.6, 6.2)); key.target.position.copy(P(0, 13.6, .8)); key.castShadow = true; key.shadow.mapSize.set(1024, 1024); key.shadow.radius = 5; key.shadow.bias = -.0004; scene.add(key, key.target);
const alarm = new THREE.PointLight(0xff3020, 0, 14, 1.6); alarm.position.copy(P(0, 12.6, 3.6)); scene.add(alarm);
const cardLight = new THREE.PointLight(0xffd9a0, 0, 5, 2); scene.add(cardLight);

// ---------- canvas helpers
function canvasTex(w, h, draw) { const c = document.createElement('canvas'); c.width = w; c.height = h; const x = c.getContext('2d', {willReadFrequently: true}); draw(x, w, h); const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; t.redraw = d => { x.clearRect(0, 0, w, h); d(x, w, h); t.needsUpdate = true; }; return t; }
const metal = (color, roughness) => new THREE.MeshStandardMaterial({color, metalness: 1, roughness, roughnessMap: polish});
const brass = metal('#d09a4c', .3), steel = metal('#a9afb5', .36), darkSteel = metal('#565b62', .5), blackSteel = metal('#24272b', .55);
const brushed = new THREE.MeshPhysicalMaterial({color: '#b4b9be', metalness: 1, roughness: .38, anisotropy: .85}); // turned on a lathe: highlights stretch around the disc
const enamel = new THREE.MeshPhysicalMaterial({color: '#0d3a2c', metalness: .1, roughness: .5, clearcoat: 1, clearcoatRoughness: .05}); // painted steel under lacquer
const woodM = new THREE.MeshPhysicalMaterial({map: T.wood, roughness: .5, clearcoat: .9, clearcoatRoughness: .1}), glassM = new THREE.MeshStandardMaterial({color: '#1d2b28', roughness: .06, metalness: .6, transparent: true, opacity: .55});
const domeM = new THREE.MeshPhysicalMaterial({color: '#fff', roughness: .02, metalness: 0, transparent: true, opacity: .07, clearcoat: 1, clearcoatRoughness: .02, depthWrite: false});
/** Machined ring or disc: [radius, height] profile spun around z, with every edge chamfered by the profile itself. */
const turned = (pts, m, seg = 96) => { const q = new THREE.Mesh(new THREE.LatheGeometry(pts.map(p => new THREE.Vector2(...p)), seg).toNonIndexed(), m); q.geometry.computeVertexNormals(); q.geometry = smoothAround(q.geometry); q.rotation.x = Math.PI / 2; q.castShadow = true; return q; };
/** Keep hard edges along the profile but shade smoothly around the circle. */
function smoothAround(g) { const p = g.attributes.position, n = g.attributes.normal, a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(); for (let i = 0; i < p.count; i += 3) { a.fromBufferAttribute(n, i); const slope = a.y, out = Math.sqrt(Math.max(0, 1 - slope * slope)); c.set(0, 0, 0); for (let k = 0; k < 3; k++) c.add(b.fromBufferAttribute(p, i + k)); const sign = Math.sign(a.x * c.x + a.z * c.z) || 1; for (let k = 0; k < 3; k++) { b.fromBufferAttribute(p, i + k); const l = Math.hypot(b.x, b.z) || 1; n.setXYZ(i + k, b.x / l * out * sign, slope, b.z / l * out * sign); } } return g; }
/** Many copies of one part, placed around a circle. */
const around = (geo, m, n, r, z, turn = () => {}) => { const q = new THREE.InstancedMesh(geo, m, n), d = new THREE.Object3D(); for (let i = 0; i < n; i++) { const a = (i + .5) / n * Math.PI * 2; d.position.set(r * Math.cos(a), r * Math.sin(a), z); d.rotation.set(0, 0, 0); turn(d, a); d.updateMatrix(); q.setMatrixAt(i, d.matrix); } q.castShadow = true; return q; };
function sign(text, w, h, o = {}) {
  const k = 200, t = canvasTex(Math.round(w * k), Math.round(h * k), (x, W, H) => {
    if (o.bg) { x.fillStyle = o.bg; x.fillRect(0, 0, W, H); x.strokeStyle = o.line || '#c9954a'; x.lineWidth = 6; x.strokeRect(12, 12, W - 24, H - 24); }
    x.fillStyle = o.col || '#e8c27a'; x.textAlign = o.align || 'center'; x.textBaseline = 'middle';
    const L = [].concat(text), tot = L.reduce((s, l) => s + (l.s || 1), 0); let y = H * (o.bg ? .1 : .02); const HH = H * (o.bg ? .8 : .96);
    for (const l of L) { const q = HH * (l.s || 1) / tot; let f = q * .82; const fam = l.f || 'Marcellus'; x.font = `${l.w || 400} ${f}px ${fam}`; const m = x.measureText(l.t || l).width, mx = W * .94; if (m > mx) x.font = `${l.w || 400} ${f * mx / m}px ${fam}`; if (l.c) x.fillStyle = l.c; x.fillText(l.t || l, o.align === 'left' ? W * .03 : W / 2, y + q / 2); y += q; }
  });
  const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshStandardMaterial({map: t, transparent: !o.bg, alphaTest: o.bg ? 0 : .05, metalness: o.metal ?? .4, roughness: .4, emissive: '#fff', emissiveMap: t, emissiveIntensity: o.glow ?? .45})); return m;
}
const put = (o, x, y, z, ry = 0) => { o.position.copy(P(x, y, z)); o.rotation.y = ry; scene.add(o); return o; };
put(sign('BANQUE EUROPÉENNE', 9.6, .82, {col: '#ffd694', glow: 1.7}), 0, -1.83, 6.8);
put(sign('Manager review', 1.6, .46, {bg: '#0f2a22'}), -5.65, 14.3, 3.35); put(sign('Security', 1.6, .46, {bg: '#0f2a22'}), 5.65, 14.3, 3.35);

// ---------- doors
function leaf(w, h, glass) { const g = new THREE.Group(), b = (x0, x1, y0, y1, m, d = .07) => { const q = new THREE.Mesh(new RoundedBoxGeometry(x1 - x0, y1 - y0, d, 2, .012), m); q.position.set((x0 + x1) / 2, (y0 + y1) / 2, 0); q.castShadow = true; g.add(q); };
  if (glass) { b(0, .16, 0, h, woodM); b(w - .16, w, 0, h, woodM); b(.16, w - .16, 0, .75, woodM); b(.16, w - .16, h - .18, h, woodM); b(.16, w - .16, 1.95, 2.05, woodM); b(.16, w - .16, .75, h - .18, glassM, .02); b(.28, w - .28, .16, .6, brass, .085); }
  else { b(0, w, 0, h, woodM); b(.16, w - .16, .2, 1.15, woodM, .1); b(.16, w - .16, 1.35, h - .25, woodM, .1); }
  for (const s of [-1, 1]) { const c = new THREE.Mesh(new THREE.CylinderGeometry(.018, .018, glass ? .9 : .28, 12), brass); c.position.set(w - .09, 1.2, s * .09); g.add(c); } return g; }
const hinge = (w, h, gl, x, y, ry, flip) => { const p = new THREE.Group(), l = leaf(w, h, gl); if (flip) l.rotation.y = Math.PI; p.add(l); put(p, x, y, .01, ry); p.userData = {base: ry, open: 0, want: 0, dir: 1}; return p; };
const dL = hinge(1.5, 3.42, true, -1.51, .1, 0), dR = hinge(1.5, 3.42, true, 1.51, .1, 0, true); dL.userData.dir = 1; dR.userData.dir = -1;
const sL = hinge(1.36, 2.76, false, -7.08, 17.78, Math.PI / 2 * -1), sR = hinge(1.36, 2.76, false, 7.08, 17.78, -Math.PI / 2); sL.userData.dir = -1; sR.userData.dir = 1;
sL.rotation.y = sL.userData.base = sR.rotation.y = sR.userData.base = -Math.PI / 2;
const doors = [dL, dR, sL, sR];
// vault door
const vd = new THREE.Group(), wheel = new THREE.Group(), vaultRing = new THREE.MeshBasicMaterial({color: '#d9b46a', toneMapped: false}); { const c = new THREE.Group(); c.position.x = -2.35;
  c.add(turned([[0, -.34], [1.7, -.34], [1.78, -.3], [1.96, -.14], [1.96, .0], [2.1, .0], [2.14, .03], [2.14, .12], [2.1, .16], [1.94, .16], [1.93, .12], [1.89, .12], [1.88, .16], [1.74, .16], [1.71, .12], [1.71, .08], [1.1, .08]], steel), // stepped plug and flange
    turned([[1.24, .08], [1.24, .2], [1.21, .235], [1.12, .235], [1.1, .21], [1.06, .21], [1.04, .235], [.99, .235], [.96, .2], [.96, .1]], brass),
    turned([[.97, .13], [.97, .17], [.8, .15], [.79, .135], [.77, .135], [.76, .148], [.56, .14], [.55, .125], [.53, .125], [.52, .138], [.0, .138]], brushed));
  const led = new THREE.Mesh(new THREE.TorusGeometry(1.08, .014, 8, 120), vaultRing); led.position.z = .215; c.add(led);
  // eight bevelled enamel plates with a locking piston in every gap
  const half = Math.PI / 8 - .085, sh = new THREE.Shape(); sh.absarc(0, 0, 1.655, -half, half, false); sh.absarc(0, 0, 1.3, half + .02, -half - .02, true); sh.closePath();
  const plate = new THREE.ExtrudeGeometry(sh, {depth: .07, bevelEnabled: true, bevelThickness: .022, bevelSize: .02, bevelSegments: 3, curveSegments: 14}); c.add(around(plate, enamel, 8, 0, .1, (d, a) => d.rotation.z = a));
  const gap = (d, a) => { const b = a + Math.PI / 8, l = Math.hypot(d.position.x, d.position.y); d.position.x = l * Math.cos(b); d.position.y = l * Math.sin(b); d.rotation.z = b + Math.PI / 2; };
  c.add(around(new THREE.CylinderGeometry(.036, .036, .5, 16), steel, 8, 1.47, .15, gap), around(new THREE.CylinderGeometry(.06, .06, .1, 20), brass, 8, 1.32, .15, gap), around(new THREE.CylinderGeometry(.06, .06, .1, 20), brass, 8, 1.63, .15, gap));
  const flat = d => { d.rotation.x = Math.PI / 2; };
  c.add(around(new THREE.CylinderGeometry(.034, .034, .05, 6), steel, 32, 2.02, .175, flat), around(new THREE.CylinderGeometry(.05, .052, .016, 20), darkSteel, 32, 2.02, .166, flat)); // hex bolts on washers
  c.add(around(new THREE.SphereGeometry(.018, 10, 6), brass, 48, 1.81, .16), around(new THREE.CylinderGeometry(.075, .085, .3, 20), brass, 16, 1.95, -.1, (d, a) => d.rotation.z = a - Math.PI / 2)); // rivets, and the bolts that slide into the wall
  for (const y of [-.85, .85]) { const arm = new THREE.Mesh(new RoundedBoxGeometry(.62, .3, .13, 3, .03), darkSteel), pin = turned([[0, -.27], [.1, -.27], [.125, -.245], [.125, -.09], [.105, -.08], [.105, .08], [.125, .09], [.125, .245], [.1, .27], [0, .27]], brushed, 32); arm.position.set(-.3, y, .2); arm.castShadow = true; pin.rotation.x = 0; pin.position.set(0, y, .2); vd.add(arm, pin); for (const x of [-.47, -.3]) { const b = new THREE.Mesh(new THREE.CylinderGeometry(.035, .035, .04, 6), brass); b.rotation.x = Math.PI / 2; b.position.set(x, y, .275); vd.add(b); } }
  wheel.add(new THREE.Mesh(new THREE.TorusGeometry(.62, .04, 16, 72), brass)); for (let i = 0; i < 5; i++) { const s = new THREE.Mesh(new THREE.CylinderGeometry(.028, .035, .62, 14), brass); s.position.set(.31 * Math.cos(i * 1.2566), .31 * Math.sin(i * 1.2566), 0); s.rotation.z = i * 1.2566 + Math.PI / 2; wheel.add(s); const k = new THREE.Mesh(new THREE.SphereGeometry(.06, 20, 14), brass); k.position.set(.72 * Math.cos(i * 1.2566), .72 * Math.sin(i * 1.2566), .0); wheel.add(k); }
  wheel.add(turned([[.2, -.3], [.2, -.24], [.17, -.21], [.12, -.19], [.12, -.04], [.15, -.02], [.15, .04], [.12, .07], [.05, .085], [0, .085]], brass, 48)); wheel.position.z = .45; c.add(wheel); vd.add(c); }
put(vd, 2.35, 19.86, 2.55); let vWant = 0, vOpen = 0;

// ---------- brass gauges, one per model
class Gauge {
  constructor(x, name, kind, initialCut = .5) {
    this.v = 0; this.want = 0; this.cut = initialCut; this.col = '#d9b46a'; this.name = name; this.kind = kind;
    const g = this.g = new THREE.Group(); g.position.copy(P(x, 14.36, 1.98)); g.rotation.y = -x * .07; g.scale.setScalar(1.12); scene.add(g);
    this.tex = canvasTex(1024, 1024, () => {}); this.face = new THREE.Mesh(new THREE.CircleGeometry(.6, 72), new THREE.MeshStandardMaterial({map: this.tex, roughness: .45, emissive: '#fff', emissiveMap: this.tex, emissiveIntensity: .22})); this.face.position.z = .06; g.add(this.face);
    g.add(turned([[0, -.13], [.6, -.13], [.65, -.1], [.665, -.06], [.665, .03], [.7, .045], [.7, .075], [.685, .095], [.655, .105], [.64, .125], [.615, .125], [.6, .1], [.6, .055]], brass), turned([[.6, .06], [.6, .1], [.585, .085], [.585, .06]], blackSteel), around(new THREE.CylinderGeometry(.013, .013, .012, 12), steel, 12, .672, .102, d => { d.rotation.x = Math.PI / 2; }));
    const glass = new THREE.Mesh(new THREE.SphereGeometry(1.55, 40, 10, 0, Math.PI * 2, 0, .392), domeM); glass.rotation.x = Math.PI / 2; glass.position.z = .1 - 1.55 * Math.cos(.392); glass.renderOrder = 4; g.add(glass); // domed cover glass
    this.halo = new THREE.Mesh(new THREE.TorusGeometry(.705, .012, 10, 96), new THREE.MeshBasicMaterial({color: '#d9b46a', toneMapped: false})); this.halo.position.z = .05; g.add(this.halo);
    const st = new THREE.Mesh(new THREE.CylinderGeometry(.05, .09, .36, 24), brass); st.position.y = -.76; g.add(st);
    this.n = new THREE.Group(); const s = new THREE.Shape([[-.018, -.12], [.018, -.12], [.006, .44], [-.006, .44]].map(p => new THREE.Vector2(...p))); const nd = new THREE.Mesh(new THREE.ExtrudeGeometry(s, {depth: .012, bevelEnabled: false}), new THREE.MeshStandardMaterial({color: '#141414', roughness: .3})); this.n.add(nd); const cap = new THREE.Mesh(new THREE.CylinderGeometry(.05, .05, .04, 32), brass); cap.rotation.x = Math.PI / 2; this.n.add(cap); this.n.position.z = .085; this.n.castShadow = true; g.add(this.n);
    // The number changes many times a second, so it has its own small picture; redrawing the whole dial made the scene stutter.
    this.num = canvasTex(320, 112, () => {}); this.num.generateMipmaps = false; this.num.minFilter = THREE.LinearFilter; const nm = new THREE.Mesh(new THREE.PlaneGeometry(.465, .163), new THREE.MeshStandardMaterial({map: this.num, roughness: .45, emissive: '#fff', emissiveMap: this.num, emissiveIntensity: .22, transparent: true})); nm.position.set(0, -.34, .062); g.add(nm);
    this.dial(); this.draw('');
  }
  draw(read) { this.read = read; this.num.redraw((x, W, H) => { x.fillStyle = '#f4ecda'; x.fillRect(0, 0, W, H); x.textAlign = 'center'; x.textBaseline = 'middle'; x.font = '700 98px Figtree'; x.fillStyle = read && this.want >= this.cut ? '#b3271b' : '#1b1712'; x.fillText(read || '–', W / 2, H / 2 + 4, W - 8); }); }
  dial() {
    const A = v => Math.PI * (.75 + 1.5 * v);
    this.tex.redraw((x, W) => { const c = W / 2, gc = this.cut; x.fillStyle = '#f4ecda'; x.fillRect(0, 0, W, W); x.lineWidth = 46; x.strokeStyle = '#2f7d57'; x.beginPath(); x.arc(c, c, 418, A(0), A(gc)); x.stroke(); x.strokeStyle = '#c33426'; x.beginPath(); x.arc(c, c, 418, A(gc), A(1)); x.stroke();
      x.strokeStyle = x.fillStyle = '#1b1712'; x.textAlign = 'center'; x.textBaseline = 'middle'; x.font = '600 50px Figtree';
      for (let i = 0; i <= 50; i++) { const a = A(i / 50), b = i % 10 === 0, r = b ? 340 : 364; x.lineWidth = b ? 9 : 4; x.beginPath(); x.moveTo(c + 388 * Math.cos(a), c + 388 * Math.sin(a)); x.lineTo(c + r * Math.cos(a), c + r * Math.sin(a)); x.stroke(); if (b) x.fillText(i * 2, c + 290 * Math.cos(a), c + 290 * Math.sin(a)); }
      x.font = '400 92px Marcellus'; x.fillText(this.name, c, c - 118); x.font = '600 40px Figtree'; x.fillText(this.kind, c, c + 104); x.font = '600 36px Figtree'; x.fillStyle = '#5b5142'; x.fillText(`cut ${Math.round(gc * 100)}%`, c, c + 374); });
  }
  tick(dt) { this.v += (this.want - this.v) * Math.min(1, dt * 2.6); const q = this.live && this.v > .02 && this.v < .97 ? Math.sin(performance.now() / 40) * .006 : 0; this.n.rotation.z = Math.PI * (.75 - 1.5 * (this.v + q)); if (this.live) { const r = Math.abs(this.want - this.v) < .004 ? pct(this.want) : (this.v * 100).toFixed(1) + '%'; if (r !== this.read) this.draw(r); } }
  glow(c, i) { this.halo.material.color.set(c).multiplyScalar(i > 0 ? 2.2 : 1); }
}
const GA = new Gauge(-3, 'Model A', 'XGBoost Tuned', cutA), GB = new Gauge(3, 'Model B', 'MLP Neural', cutB);

// light strip under the counter top and the ring on the vault door follow the verdict
const strip = new THREE.Mesh(new RoundedBoxGeometry(3.66, .016, .016, 1, .006), new THREE.MeshBasicMaterial({toneMapped: false})); put(strip, 0, 13.74, 1.015);
const signal = {now: new THREE.Color('#ffc97a'), want: new THREE.Color('#ffc97a')}; signal.tick = dt => { signal.now.lerp(signal.want, Math.min(1, dt * 5)); strip.material.color.copy(signal.now).multiplyScalar(1.9); vaultRing.color.copy(signal.now).multiplyScalar(2.1); };

// ---------- floating card and beams
const cardT = canvasTex(860, 540, () => {}), card = new THREE.Mesh(new RoundedBoxGeometry(.43, .27, .012, 4, .006), [0, 1, 2, 3, 4, 5].map(i => i === 4 || i === 5 ? new THREE.MeshPhysicalMaterial({map: cardT, roughness: .45, metalness: .3, clearcoat: 1, clearcoatRoughness: .03, emissive: '#fff', emissiveMap: cardT, emissiveIntensity: .35}) : brass)); card.visible = false; scene.add(card);
const drawCard = (c, declined) => cardT.redraw((x, W, H) => { const g = x.createLinearGradient(0, 0, W, H); g.addColorStop(0, declined ? '#8f1d14' : '#17503f'); g.addColorStop(1, declined ? '#3d0a07' : '#0b2a21'); x.fillStyle = g; x.fillRect(0, 0, W, H); x.fillStyle = '#d9b46a'; x.beginPath(); x.roundRect(64, 190, 116, 88, 14); x.fill(); x.strokeStyle = '#7d6230'; x.lineWidth = 4; for (const y of [220, 248]) { x.beginPath(); x.moveTo(64, y); x.lineTo(180, y); x.stroke(); } x.fillStyle = '#f3ead8'; x.font = '400 54px Marcellus'; x.fillText('Banque Européenne', 60, 104); x.font = '700 108px Figtree'; x.fillText(money(c.amt), 60, 430);
  if (declined) { x.save(); x.translate(W / 2, H / 2 + 10); x.rotate(-.16); x.fillStyle = '#fff4e6'; x.fillRect(-370, -78, 740, 156); x.fillStyle = '#b3271b'; x.textAlign = 'center'; x.textBaseline = 'middle'; x.font = '800 132px Figtree'; x.fillText('DECLINED', 0, 8); x.restore(); } });
const arc = (side, x) => new THREE.TubeGeometry(new THREE.QuadraticBezierCurve3(P(x + side * .2, 13.5, 2.15), P((x + side * .2 + side * 2.5) / 2, 13.4, 2.75), P(side * 2.5, 14.0, 2.05)), 80, .018, 10);
const beam = side => { const u = {t: {value: 0}, p: {value: 0}, c: {value: new THREE.Color('#ffd28a')}};
  const q = new THREE.Mesh(arc(side, 0), new THREE.ShaderMaterial({uniforms: u, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, vertexShader: 'varying vec2 v;void main(){v=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}', fragmentShader: 'varying vec2 v;uniform float t,p;uniform vec3 c;void main(){float f=.55+.45*sin(v.x*70.-t*16.);gl_FragColor=vec4(c*(1.3+f*2.2),step(v.x,p)*(.35+.65*f));}'})); q.visible = false; q.u = u; scene.add(q); return q; };
const beams = [beam(-1), beam(1)]; card.x = 0;
function cardAt(x) { if (card.x === x) return; card.x = x; beams.forEach((b, i) => { b.geometry.dispose(); b.geometry = arc(i ? 1 : -1, x); }); }

// ---------- fraud alarm: brass grille that rises from the counter, and a turning beacon on each gauge
const grille = {g: new THREE.Group(), open: 0, want: 0}; { const N = 23, W = 4.1, H = 1.75, d = new THREE.Object3D();
  const rods = new THREE.InstancedMesh(new THREE.CylinderGeometry(.022, .022, H, 12).translate(0, H / 2, 0), brass, N); for (let i = 0; i < N; i++) { d.position.set((i / (N - 1) - .5) * W, 0, 0); d.updateMatrix(); rods.setMatrixAt(i, d.matrix); } rods.frustumCulled = false;
  const rail = new THREE.Mesh(new RoundedBoxGeometry(W + .12, .09, .09, 2, .02), brass), mid = new THREE.Mesh(new RoundedBoxGeometry(W + .06, .05, .06, 2, .012), brass); rods.castShadow = rail.castShadow = true; grille.g.add(rods, rail, mid); put(grille.g, 0, 14.45, 1.06); grille.g.visible = false;
  grille.tick = dt => { grille.open += (grille.want - grille.open) * Math.min(1, dt * 7); const o = grille.open; grille.g.visible = o > .01; rods.scale.y = Math.max(.001, o); rail.position.y = H * o; mid.position.y = H * .5 * o; }; }
const beacon = {on: 0, want: 0, turn: 0, set: []}; for (const s of [-1, 1]) { const g = new THREE.Group(), lamp = new THREE.MeshStandardMaterial({color: '#5a0d08', emissive: '#ff2a18', emissiveIntensity: 0, roughness: .3}), base = new THREE.Mesh(new THREE.CylinderGeometry(.13, .15, .07, 32), brass), dome = new THREE.Mesh(new THREE.SphereGeometry(.105, 28, 16, 0, Math.PI * 2, 0, Math.PI / 2), lamp); dome.position.y = .035; dome.scale.y = 1.35;
  const u = {k: {value: 0}}, m = new THREE.ShaderMaterial({uniforms: u, transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, vertexShader: 'varying vec2 v;void main(){v=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}', fragmentShader: 'varying vec2 v;uniform float k;void main(){gl_FragColor=vec4(vec3(1.,.13,.07)*k*pow(clamp(v.y,0.,1.),2.2)*.55,1.);}'}), rays = new THREE.Group();
  for (const q of [-1, 1]) { const c = new THREE.Mesh(new THREE.CylinderGeometry(.05, .62, 3.4, 28, 1, true).translate(0, -1.7, 0), m); c.rotation.z = q * Math.PI / 2; rays.add(c); } rays.position.y = .1; rays.visible = false; g.add(base, dome, rays); put(g, s * 3, 14.36, 2.86); beacon.set.push({lamp, rays, u}); }
beacon.tick = dt => { beacon.on += (beacon.want - beacon.on) * Math.min(1, dt * 6); if (!calm) beacon.turn += dt * 4.2; for (const b of beacon.set) { b.rays.visible = beacon.on > .02; b.rays.rotation.y = beacon.turn; b.u.k.value = beacon.on; b.lamp.emissiveIntensity = beacon.on * 5; } const r = calm ? 0 : beacon.on * 2.6; alarm.position.set(Math.cos(beacon.turn) * r, 3.6, -12.6 + Math.sin(beacon.turn) * r * .6); };

// ---------- people
const clip = (k, hipRest) => { const m = moves[k], tr = [], n = m.h.length, last = m.h[n - 1][2] - m.h[0][2], walk = /walk|run/.test(k), rs = hipRest / (m.ref ?? m.h[0][1]);
  for (const b in m.b) { if (/Nub$|Motion/.test(b)) continue; const s = atob(m.b[b]), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); const q = new Int16Array(u.buffer), f = Float32Array.from(q, v => v / 32767); tr.push(new THREE.QuaternionKeyframeTrack(THREE.PropertyBinding.sanitizeNodeName(b) + '.quaternion', Array.from({length: f.length / 4}, (_, i) => i * m.dt), f)); }
  tr.push(new THREE.VectorKeyframeTrack('Bip01.position', m.h.map((_, i) => i * m.dt), m.h.flatMap((h, i) => [h[0], h[1] * rs, h[2] - (walk ? last * i / (n - 1) : 0)]))); const c = new THREE.AnimationClip(k, -1, tr); c.speed = last / ((n - 1) * m.dt); return c; };
const UP = new THREE.Vector3(0, 1, 0), va = new THREE.Vector3(), vb = new THREE.Vector3(), qa = new THREE.Quaternion(), qb = new THREE.Quaternion(), qc = new THREE.Quaternion(), qd = new THREE.Quaternion();
const wrap = a => Math.atan2(Math.sin(a), Math.cos(a));
// Arm poses: directions for upper arm, forearm and hand. A person's left is +x when they face +z.
const POSES = {
  halt: (p, k, s) => k === 'R' ? [p.dir(s, .12, .05, 1), p.dir(s, -.05, .3, 1), p.dir(s, 0, 1, .25)] : [p.dir(s, .45, -.9, .25), p.dir(s, .25, -.35, .9)], // palm out: stop
  surrender: (p, k, s) => [p.dir(s, .95, .1, .3), p.dir(s, .12, 1, .22), p.dir(s, 0, 1, .1)],
  cuffed: (p, k, s) => [p.dir(s, .22, -1, -.42), p.dir(s, -.62, -.5, -.55), p.dir(s, -.8, -.4, -.2)], // hands behind the back
  hold: (p, k, s) => { const q = p.held; if (!q || k !== p.arm) return null; const from = p.b[k + 'UpperArm'].getWorldPosition(new THREE.Vector3()), to = q.b[(k === 'R' ? 'L' : 'R') + 'Forearm'].getWorldPosition(new THREE.Vector3()), d = to.sub(from); return [d.clone().add(new THREE.Vector3(0, -.22, 0)), d.clone().add(new THREE.Vector3(0, .12, 0))]; },
};
class Person {
  constructor(g, sex, walk) { this.o = new THREE.Group(); this.o.add(g.scene); scene.add(this.o); let hip = .9; g.scene.traverse(o => { if (o.name === 'Bip01') hip = o.position.y; if (o.isMesh) { const hair = o.material.name.startsWith('opacity'); o.castShadow = !hair; if (hair) o.layers.set(1); /* the floor mirrors skip layer 1 */ o.receiveShadow = true; o.frustumCulled = false; const m = o.material; m.envMapIntensity = .85; m.metalness = 0; if (m.name.startsWith('opacity')) { m.transparent = false; m.alphaTest = .35; m.side = THREE.DoubleSide; } } });
    this.mx = new THREE.AnimationMixer(g.scene); this.c = {}; for (const [n, k] of Object.entries({walk, run: sex + '_run', idle: sex + '_idle', talk: 'm_talk', nerv: 'm_nerv'})) { const a = this.mx.clipAction(clip(k, hip)); a.sp = a.getClip().speed; if (n !== 'walk' && n !== 'run') a.setLoop(THREE.LoopPingPong); this.c[n] = a; } this.cur = null; this.play('idle', 0); this.o.visible = false; this.v = 0; this.pose = null; this.look = null; this.w = {pose: 0, look: 0, yaw: 0};
    this.b = {}; g.scene.traverse(o => { const m = /^Bip01_?(Neck|Head|Spine1|([LR])_?(UpperArm|Forearm|Hand))$/.exec(o.name.replace(/ /g, '_')); if (m) this.b[m[2] ? m[2] + m[3] : m[1]] = o; }); }
  play(n, f = .35) { if (this.cur === n) return; const a = this.c[n]; a.reset().setEffectiveWeight(1).play(); if (this.cur && f) this.c[this.cur].crossFadeTo(a, f, false); else if (this.cur) this.c[this.cur].stop(); this.cur = n; }
  at(x, y, ry) { this.o.position.copy(P(x, y, 0)); this.o.rotation.y = ry; this.v = 0; this.follow = this.pose = this.look = null; this.w = {pose: 0, look: 0, yaw: 0}; }

  // ---------- on top of the recorded movement: head turns and arm poses
  /** Turn a bone by a world-space rotation. */
  spin(bone, q) { bone.parent.getWorldQuaternion(qa); bone.quaternion.premultiply(qa.clone().invert().multiply(q).multiply(qa)); }
  /** Point a bone (its length runs along local x) in a world direction, by weight w. */
  aim(bone, dir, w) { va.set(1, 0, 0).applyQuaternion(bone.getWorldQuaternion(qb)); this.spin(bone, qc.identity().slerp(qd.setFromUnitVectors(va, vb.copy(dir).normalize()), w)); }
  /** Direction from body space: side (+ is this arm's outside), up, forward. */
  dir(side, s, u, f) { return new THREE.Vector3(side * s, u, f).applyAxisAngle(UP, this.o.rotation.y); }
  finish(dt) {
    const w = this.w, B = this.b; let yaw = 0;
    if (this.look) { const t = this.look.o ? this.look.o.position : this.look, a = wrap(Math.atan2(t.x - this.o.position.x, t.z - this.o.position.z) - this.o.rotation.y); yaw = Math.abs(a) > 2.7 ? 0 : THREE.MathUtils.clamp(a, -1.15, 1.15); }
    w.yaw += (yaw - w.yaw) * Math.min(1, dt * 5); if (Math.abs(w.yaw) > .01) for (const [b, k] of [['Spine1', .2], ['Neck', .35], ['Head', .45]]) this.spin(B[b], qc.setFromAxisAngle(UP, w.yaw * k));
    if (this.pose) this.last = this.pose; w.pose += ((this.pose ? 1 : 0) - w.pose) * Math.min(1, dt * 6); if (w.pose < .01 || !this.last) return;
    for (const [k, side] of [['L', 1], ['R', -1]]) { const d = POSES[this.last](this, k, side); if (!d) continue; this.aim(B[k + 'UpperArm'], d[0], w.pose); this.aim(B[k + 'Forearm'], d[1], w.pose); if (d[2]) this.aim(B[k + 'Hand'], d[2], w.pose); }
  }
}
const guardTwin = {scene: clone(folk[1].scene)};
const people = {guard2: new Person(guardTwin, 'm', 'g_walk'), teller: new Person(folk[0], 'm', 'g_walk'), guard: new Person(folk[1], 'm', 'g_walk'), f5: new Person(folk[2], 'f', 'f_walk'), m13: new Person(folk[3], 'm', 'g_walk'), m3: new Person(folk[4], 'm', 'g_walk'), f9: new Person(folk[5], 'f', 'f_walk')};
people.left = new Person(folk[6], 'f', 'f_walk'); people.right = new Person(folk[7], 'f', 'f_walk');
// Three windows at the counter, each with its own receptionist and its own line. The ropes already split the hall in three.
const WINDOWS = [{n: 1, x: -1.4, side: -1, staff: people.left}, {n: 2, x: 0, side: 0, staff: people.teller}, {n: 3, x: 1.4, side: 1, staff: people.right}], MIDDLE = WINDOWS[1];
for (const w of WINDOWS) { w.line = []; w.next = 0; w.staff.desk = w; w.staff.at(w.x, 15.45, 0); w.staff.o.visible = true; }
/** Copies of the customers in other clothes, so three lines never run out of people. */
const WALKERS = ['f5', 'm3', 'f9', 'm13']; function dressed(k, g, sex, tint) { const o = clone(g.scene); o.traverse(m => { if (m.isMesh) { m.material = m.material.clone(); if (m.material.name.startsWith('body')) m.material.color.set(tint); } }); people[k] = new Person({scene: o}, sex, sex === 'f' ? 'f_walk' : 'g_walk'); people[k].kin = g; WALKERS.push(k); }
for (const [k, i] of [['f5', 2], ['m13', 3], ['m3', 4], ['f9', 5]]) people[k].kin = folk[i];
for (const [k, i, sex, tint] of [['f5b', 2, 'f', '#9fb4d8'], ['m13b', 3, 'm', '#c9b48e'], ['m3b', 4, 'm', '#a9bfae'], ['f9b', 5, 'f', '#d8a9a0']]) dressed(k, folk[i], sex, tint);

const vaultStuff = new THREE.Group(); scene.add(vaultStuff); const putV = (...a) => { const o = put(...a); vaultStuff.add(o); return o; };
// ---------- vault contents: one locker per test fraud, one card per innocent customer stopped
{ const cw = .6, ch = .565, plate = new RoundedBoxGeometry(cw - .035, ch - .035, .05, 2, .012), knob = new THREE.CylinderGeometry(.032, .038, .05, 20), rim = new THREE.TorusGeometry(.075, .009, 8, 28), slot = new THREE.BoxGeometry(.2, .055, .012);
  const lock = new THREE.MeshStandardMaterial({color: '#dcbd84', metalness: .8, roughness: .4}), red = new THREE.MeshBasicMaterial({color: new THREE.Color(1.15, .07, .035), toneMapped: false}), d = new THREE.Object3D();
  for (const [s, miss] of [[-1, MODEL_A.fn], [1, MODEL_B.fn]]) { const cells = [...Array(FRAUDS).keys()], out = new Set(); let r = 7 + s; while (out.size < miss) { r = (r * 73 + 41) % 997; out.add(r % FRAUDS); }
    const N = FRAUDS, pl = new THREE.InstancedMesh(plate, lock, N), kn = new THREE.InstancedMesh(knob, steel, N), ri = new THREE.InstancedMesh(rim, steel, N), sl = new THREE.InstancedMesh(slot, darkSteel, N), hole = new THREE.InstancedMesh(new THREE.PlaneGeometry(cw - .05, ch - .05), red, miss); let h = 0;
    for (const i of cells) { const y = 21.7 + cw * (Math.floor(i / 5) + .5), z = .57 + ch * (i % 5 + .5), op = out.has(i), ry = -s * Math.PI / 2; const place = (m, k, ox, oy, oz, rx) => { d.position.copy(P(s * 3.33, y, z)); d.rotation.set(0, ry, 0); if (op) { d.translateX(-cw / 2 + .02); d.rotateY(-1.75); d.translateX(cw / 2); } d.translateX(ox); d.translateY(oy); d.translateZ(oz); if (rx) d.rotateX(Math.PI / 2); d.updateMatrix(); m.setMatrixAt(k, d.matrix); };
      place(pl, i, 0, 0, 0); place(kn, i, .15, 0, .045, 1); place(ri, i, .15, 0, .03); place(sl, i, -.09, .12, .028); if (op) { d.position.copy(P(s * 3.375, y, z)); d.rotation.set(0, ry, 0); d.updateMatrix(); hole.setMatrixAt(h++, d.matrix); } }
    vaultStuff.add(pl, kn, ri, sl, hole); }
  putV(sign([{t: `Model A (XGBoost) caught ${MODEL_A.tp} of ${FRAUDS}`, s: 1.2}, {t: `${MODEL_A.fn} frauds got away`, s: .7, c: '#ff9a86'}], 5.6, .98, {glow: .9}), -3.27, 29.4, 4.0, Math.PI / 2);
  putV(sign([{t: `Model B (MLP) caught ${MODEL_B.tp} of ${FRAUDS}`, s: 1.2}, {t: `${MODEL_B.fn} frauds got away`, s: .7, c: '#ff9a86'}], 5.6, .98, {glow: .9}), 3.27, 29.4, 4.0, -Math.PI / 2);
  const cg = new RoundedBoxGeometry(.34, .012, .215, 2, .005), cols = ['#1f5b49', '#f3ead8', '#b98d4c', '#274b73', '#8c2f2a'], glass = new THREE.MeshPhysicalMaterial({color: '#dff', roughness: .03, metalness: 0, transparent: true, opacity: .13, side: THREE.DoubleSide, depthWrite: false, envMapIntensity: 2.2});
  let q = 3; const rnd = () => (q = (q * 16807) % 2147483647) / 2147483647;
  for (const [x, n, l] of [[-1.9, BASE_A.fp, 'Paper A Baseline'], [0, MODEL_A.fp, 'Model A (XGBoost)'], [1.9, MODEL_C.fp, 'Chief Model C']]) { const m = new THREE.InstancedMesh(cg, new THREE.MeshStandardMaterial({roughness: .35, metalness: .15}), n);
    for (let i = 0; i < n; i++) { const a = rnd() * 6.28, r = .27 * Math.sqrt(rnd()); d.position.copy(P(x + r * Math.cos(a), 30.9 + r * Math.sin(a), .705 + Math.floor(i / 2.6) * .0165)); d.rotation.set((rnd() - .5) * .1, rnd() * 6.28, (rnd() - .5) * .1); d.updateMatrix(); m.setMatrixAt(i, d.matrix); m.setColorAt(i, new THREE.Color(cols[Math.floor(rnd() * 5)])); } m.castShadow = true; vaultStuff.add(m);
    const g = new THREE.Mesh(new THREE.CylinderGeometry(.55, .55, 1.72, 64, 1, true), glass); g.renderOrder = 3; putV(g, x, 30.9, .69 + .86); const cap = new THREE.Mesh(new THREE.CylinderGeometry(.6, .6, .07, 64), brass); putV(cap, x, 30.9, 2.44);
    putV(sign([{t: String(n), s: 1.5, c: '#ffe0a3'}, {t: l, s: .42, c: '#f3ead8'}], 1.75, 1.05, {glow: 1}), x, 32.36, 3.1); }
  putV(sign('Innocent customers stopped', 5.4, .5, {glow: 1}), 0, 32.36, 4.0);
}

// ---------- reflections: capture each room once
await Promise.all(pend);
const pm = new THREE.PMREMGenerator(R), room = pm.fromScene(new RoomEnvironment(), .04).texture; scene.environment = room; scene.environmentIntensity = .5;
baked.forEach(([m]) => m.envMap = room);
// Build every shader in parallel before the first render; one by one this took about 14 s on a laptop.
{ const t = new THREE.WebGLRenderTarget(4, 4, {type: THREE.HalfFloatType}); R.setRenderTarget(t); const ready = R.compileAsync(scene, cam); R.setRenderTarget(null); await ready; t.dispose(); }
const sky = await nightSky; if (sky) { scene.background = sky; scene.backgroundIntensity = .55; }
// Rooms are captured in high dynamic range with the lamps at their true, far brighter level, so metal and lacquer get crisp highlights.
const lamps = Object.keys(cache).filter(k => /(warm|strip)$/.test(k)).map(k => [cache[k], cache[k].emissiveIntensity]); lamps.forEach(([m, e]) => { m.emissiveIntensity = e * 4; });
const envs = {}; for (const [k, p, gs] of [['ext', P(0, -7, 1.8), ['ext', 'efl']], ['vau', P(0, 26, 2.2), ['vau', 'vfl']], ['lob', P(0, 10, 2.6), ['lob', 'flo']]]) { mirIn.visible = mirOut.visible = false; const rt = new THREE.WebGLCubeRenderTarget(256, {type: THREE.HalfFloatType, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter}), cc = new THREE.CubeCamera(.1, 60, rt); cc.position.copy(p); scene.add(cc); cc.updateMatrixWorld(true); const tm = R.toneMapping; R.toneMapping = THREE.NoToneMapping; cc.update(R, scene); R.toneMapping = tm; envs[k] = pm.fromCubemap(rt.texture).texture; scene.remove(cc); baked.forEach(([m, g]) => { if (gs.includes(g)) { m.envMap = envs[k]; m.needsUpdate = true; } }); }
lamps.forEach(([m, e]) => { m.emissiveIntensity = e; });
let room_ = ''; function setRoom(k) { if (k === room_) return; room_ = k; scene.environment = envs[k]; scene.environmentIntensity = k === 'ext' ? 1.2 : 1; }

// ---------- camera
const rt = new THREE.WebGLRenderTarget(4, 4, {type: THREE.HalfFloatType, samples: 4}), comp = new EffectComposer(R, rt); comp.addPass(new RenderPass(scene, cam)); const bloom = new UnrealBloomPass(new THREE.Vector2(4, 4), .32, .55, 1.15); comp.addPass(bloom); comp.addPass(new OutputPass());
const SHOT = {ext: [P(0, -17.6, 1.05), P(0, 0, 2.9)], desk: [P(2.5, 6.0, 2.25), P(-.25, 14.2, 1.95)], verdict: [P(.55, 7.3, 2.1), P(0, 14.4, 1.9)], v0: [P(0, 21.7, 2.15), P(0, 31, 1.75)], v1: [P(0, 24.5, 2.1), P(0, 31, 1.95)], v2: [P(.9, 24.4, 2.05), P(1.4, 31, 1.7)]};
const pos = SHOT.ext[0].clone(), look = SHOT.ext[1].clone(); let mv = null, aspect = 1;
const ez = t => t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
function fly(k, dur = 2.4, via = []) { let [p, l] = SHOT[k]; if (k === 'verdict' && aspect < 1.2) p = P(.35, aspect < .8 ? 5.4 : 6.8, 2.3); if (k === 'desk' && aspect < .8) p = P(.9, 3.9, 2.6); if (calm) { pos.copy(p); look.copy(l); mv = null; return Promise.resolve(); } mv?.done(); return new Promise(done => { mv = {c: new THREE.CatmullRomCurve3([pos.clone(), ...via, p], false, 'centripetal'), l0: look.clone(), l1: l, t: 0, dur, done}; }); }
// Looking around: drag, or hold the arrow keys. Sideways there is no limit, so a full turn is possible.
const tilt = v => THREE.MathUtils.clamp(v, -.6, .75), held = new Set(), ARROWS = {ArrowLeft: [1, 0], ArrowRight: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1]};
addEventListener('keydown', e => { if (!ARROWS[e.key] || e.ctrlKey || e.altKey || e.metaKey || paused || e.target.closest?.('input, textarea, select, dialog, #panel')) return; e.preventDefault(); held.add(e.key); hooks.turned(); });
addEventListener('keyup', e => held.delete(e.key)); addEventListener('blur', () => held.clear());
/** Back to the front view the short way round, however many turns were made. */
function faceFront() { yaw = Math.atan2(Math.sin(yaw), Math.cos(yaw)); yw = pw = 0; }
let yaw = 0, pit = 0, yw = 0, pw = 0, drag = null; view.addEventListener('pointerdown', e => { drag = [e.clientX, e.clientY, yw, pw]; view.setPointerCapture(e.pointerId); }); view.addEventListener('pointermove', e => { if (!drag) return; yw = drag[2] + (e.clientX - drag[0]) * .0035; if (Math.abs(e.clientX - drag[0]) > 30) hooks.turned(); pw = tilt(drag[3] + (e.clientY - drag[1]) * .002); }); const endDrag = () => drag = null; view.addEventListener('pointerup', endDrag); view.addEventListener('pointercancel', endDrag);
function size() { const w = view.clientWidth, h = view.clientHeight; R.setSize(w, h, false); comp.setPixelRatio(R.getPixelRatio()); comp.setSize(w, h); aspect = w / h; cam.aspect = aspect; const need = 66 * Math.PI / 180; cam.fov = Math.min(90, Math.max(42, 2 * Math.atan(Math.tan(need / 2) / aspect) * 180 / Math.PI)); cam.updateProjectionMatrix(); } new ResizeObserver(size).observe(view); size();

// ---------- scene script
let pace = 1, run = 0, now = 0, slow = 1, slowW = 1, waits = []; class Stop extends Error {}
const wait = (s, r = run) => new Promise((ok, no) => waits.push({t: now + s, ok, no, r}));
function walk(p, pts, speed, face) { p.follow = null; p.face = undefined; return new Promise((ok, no) => { p.path = {pts: pts.map(q => P(q[0], q[1], 0)), speed, ok: () => { p.path = null; if (face !== undefined) p.face = face; ok(); }, no}; }); }
const gait = (p, dt) => { if (p.v < .05) { if (p.cur === 'walk' || p.cur === 'run') p.play(p.rest || 'idle', .3); return; } const n = p.v > (p.cur === 'run' ? 1.9 : 2.2) ? 'run' : 'walk'; if (p.cur !== n) p.play(n, .25); p.c[n].timeScale = THREE.MathUtils.clamp(p.v / p.c[n].sp, .55, 1.6); };
/** Turn towards a heading at a human pace; returns how far off it still is. */
const steer = (p, want, rate, dt) => { const e = wrap(want - p.o.rotation.y); p.o.rotation.y += THREE.MathUtils.clamp(e * Math.min(1, dt * 9), -rate * dt, rate * dt); return Math.abs(wrap(want - p.o.rotation.y)); };
function move(p, dt) {
  const o = p.o;
  if (p.path) { // people move where their body points, slow down for corners and ease in and out
    const q = p.path, run = q.speed > 2.2, last = q.pts.length === 1; v3.subVectors(q.pts[0], o.position); v3.y = 0; const d = v3.length();
    const off = d > .12 ? steer(p, Math.atan2(v3.x, v3.z), run ? 6.5 : 4.2, dt) : 0; let want = q.speed * Math.max(.12, Math.cos(Math.min(off, 1.5))); if (last && !q.through) want = Math.min(want, Math.sqrt(2 * (run ? 5 : 2) * d) + .12);
    p.v += THREE.MathUtils.clamp(want - p.v, -(run ? 7 : 4) * dt, (run ? 6 : 2.8) * dt); const s = p.v * dt;
    if (last && d < .5) { if (d <= s + .02) { o.position.x = q.pts[0].x; o.position.z = q.pts[0].z; p.v = 0; q.ok(); } else o.position.addScaledVector(v3, s / d); }
    else { o.position.x += Math.sin(o.rotation.y) * s; o.position.z += Math.cos(o.rotation.y) * s; if (!last && d < (run ? .55 : .4)) q.pts.shift(); }
  } else if (p.follow) { // stay beside or behind someone, matching their pace
    const {who, side, back} = p.follow, h = who.o.rotation.y, tight = Math.abs(who.o.position.x) > 5 ? .35 : 1, b = back + (1 - tight) * .45; vb.set(who.o.position.x + (Math.cos(h) * side * tight - Math.sin(h) * b), 0, who.o.position.z + (-Math.sin(h) * side * tight - Math.cos(h) * b));
    v3.subVectors(vb, o.position); v3.y = 0; const d = v3.length(), want = Math.min(2.1, d * 3.2); p.v += THREE.MathUtils.clamp(want - p.v, -6 * dt, 5 * dt); if (d > .01) o.position.addScaledVector(v3, Math.min(1, p.v * dt / d)); if (d < .06 && who.v < .05) p.v = 0;
    steer(p, d > .5 ? Math.atan2(v3.x, v3.z) : h, 4.5, dt);
  } else { p.v = 0; if (p.face !== undefined) { const off = steer(p, p.face, 3.4, dt); if (off > .3) p.v = .45; } }
  gait(p, dt);
}
const mood = {want: new THREE.Color(1, 1, 1), key: 110, alarm: 0, blink: 0}; const light = (r, g, b, k = 110, a = 0, col = '#ff3020', blink = 0) => { mood.want.setRGB(r, g, b); mood.key = k; mood.alarm = a; alarm.color.set(col); mood.blink = blink; };
export const say = (t, s = '') => { const e = $('say'); e.textContent = t; if (s) { const q = document.createElement('span'); q.textContent = s; e.append(q); } };
const turn = Math.PI;

// ---------- walking to the windows and away again
const DOOR_IN = w => [.4 + w.side * .3, 4.6], spot = (w, i) => i ? [w.side ? w.side * 1.95 : .42, 11.55 - (i - 1) * .95] : [w.x, 13.1];
const wayIn = (w, i) => [...(w.side ? [[w.side * 1.6, 6.9], [w.side * 1.75, 9]] : [[.42, 8]]), ...(i ? [] : [spot(w, 1)]), spot(w, i)];
const wayOut = w => w.side ? [[w.side * 2.25, 12.3], [w.side * 2.7, 10.6], [w.side * 2.5, 8.2], [w.side * 1.1, 4.8], [w.side * .7, 3.2]] : [[-.45, 11.6], [-.45, 5], [-.45, 3.2]];
const toManager = w => [[w.x - .35, 12.3], [-4.6, 12.4], [-5.6, 13.4], [-5.75, 17.1], [-8.6, 17.1]], toSecurity = w => [[w.x + .5, 12.3], [4.6, 12.4], [5.6, 13.4], [5.85, 16.9], [8.8, 17.1]];
/** Someone who is not in the hall yet; people whose double is in the hall come last. */
function freeWalker() { const out = WALKERS.filter(k => !people[k].o.visible && !people[k].leaving), seen = new Set(WALKERS.filter(k => people[k].o.visible).map(k => people[k].kin)), k = out.find(k => !seen.has(people[k].kin)) || out[0]; if (!k) return null; WALKERS.push(...WALKERS.splice(WALKERS.indexOf(k), 1)); return people[k]; }

// People walk out on their own while the next customer comes in.
const holdDoors = () => { for (const d of [sL, sR]) d.userData.want = Object.values(people).some(p => p.leaving?.door === d) ? 1 : 0; };
function leave(p, pts, speed, door, guard) { const t = p.leaving = {door}; if (guard) guard.leaving = t; const done = () => { for (const q of [p, guard]) if (q && q.leaving === t) { q.leaving = null; q.o.visible = false; q.follow = q.pose = q.look = null; } holdDoors(); }; walk(p, pts, speed).then(done, done); holdDoors(); }

// ---------- everyday customers at the two side windows. They are not scored; they step aside when a queue arrives.
const crowd = {on: true, eyes: null, size: 2};
const arrive = (q, pts, speed) => { q.here = false; walk(q.p, pts, speed, turn).then(() => { q.here = true; }, () => {}); };
/** One place forward. Someone still on the way in first walks to the end of the old line, so nobody cuts through the ropes. */
const moveUp = (w, q, i, speed) => arrive(q, [...(q.p.path ? q.p.path.pts.map(v => [v.x, -v.z]) : []), spot(w, i)], speed);
function regular(w, at) { const p = freeWalker(); if (!p) return; const i = w.line.length, q = {p, here: !!at, left: 7 + Math.random() * 9}; w.line.push(q); p.regular = true; p.o.visible = true; p.rest = 'idle';
  if (at) { p.at(...spot(w, i), turn); p.face = turn; } else { p.at(...DOOR_IN(w), turn); arrive(q, wayIn(w, i), 1.4); } p.look = w.staff; }
crowd.tick = dt => { if (!crowd.on) return;
  for (const w of WINDOWS) { if (!w.side) continue; const q = w.line[0]; for (const o of w.line) o.p.look = crowd.eyes || w.staff; w.staff.look = crowd.eyes || (q?.here ? q.p : null); w.staff.play(q?.here && !crowd.eyes && q.left % 6 > 1.6 ? 'talk' : 'idle');
    if (q?.here && !crowd.eyes && (q.left -= dt) < 0) { w.line.shift(); q.p.regular = false; q.p.look = null; leave(q.p, wayOut(w), 1.4); w.line.forEach((o, i) => moveUp(w, o, i, 1.3)); w.next = 1.5 + Math.random() * 4; }
    if ((w.next -= dt) < 0 && w.line.length < crowd.size && where === 'desk') { regular(w); w.next = 4 + Math.random() * 5; } } };
/** The everyday customers finish and go, so all three windows are free for a queue. */
function clearLines() { for (const w of WINDOWS) { for (const {p} of w.line) if (p.regular) { p.regular = false; p.look = null; leave(p, Math.abs(p.o.position.z) > 12.4 ? wayOut(w) : wayOut(w).slice(1), 1.6); } w.line = []; } }

/** Card, beams, gauges, alarm and lights back to rest. */
function clearDesk() {
  card.visible = false; beams.forEach(b => b.visible = false); cardLight.intensity = 0; slowW = 1; light(1, 1, 1); grille.want = beacon.want = 0; signal.want.set('#ffc97a'); crowd.eyes = null;
  for (const g of [GA, GB]) { g.want = 0; g.live = false; g.glow('#d9b46a', 0); g.draw(''); }
}
function clearStage(keepLeavers) {
  run++; waits = waits.filter(w => (w.no(new Stop), false));
  for (const k in people) { const p = people[k]; if (p.regular || (p.leaving && (keepLeavers || p.leaving.door === undefined))) continue; p.leaving = null; if (p.path) { const n = p.path.no; p.path = null; n(new Stop); } if (!p.desk) p.o.visible = false; p.rest = 'idle'; p.play('idle', p.desk ? .3 : 0); p.face = undefined; p.v = 0; p.follow = p.pose = p.look = null; }
  for (const w of WINDOWS) { if (w.line.some(q => !q.p.regular)) w.line = []; w.staff.o.position.copy(P(w.x, 15.45, 0)); w.staff.o.rotation.y = 0; }
  crowd.on = true; clearDesk(); holdDoors();
}
const bg = q => (q.catch(() => {}), q);

/**
 * One customer: walks in, both models score the card, the bank reacts.
 * c = {id, amount, features, true_label: 1 | 0 | null}; score() resolves to {a, b}.
 * Resolves true when the scene finished, false when something else replaced it.
 */
export async function play(c, score) {
  clearStage(); const p = freeWalker(), r = run, w = MIDDLE; pace = 1; faceFront(); const scored = score(); bg(scored);
  try {
    say(`${money(c.amount)} at the desk`, 'Both models will score the same card.'); if ((!mv || mv.dur < 3) && pos.distanceTo(SHOT.desk[0]) > .1) fly('desk', 1.8);
    p.o.visible = true; p.at(0, 6.4, turn); w.staff.look = p; p.look = w.staff; await walk(p, [[0, 13.1]], 1.55, turn); fly('verdict', 2.2);
    await judge(w, p, c, scored, false); signal.want.set('#ffc97a'); return true;
  } catch (e) { return failed(e, r); }
}
function failed(e, r) { if (!(e instanceof Stop) && r === run) { clearStage(); say('The models could not score this card', e.message); } return false; }

/**
 * A queue: customers spread over the three windows and wait their turn. There is one pair of models, so cards are
 * scored one after another, going round the windows. next() returns the next customer, or nothing at the end.
 */
export async function serve(next, score) {
  clearLines(); clearStage(true); crowd.on = false; const r = run; pace = 1.25; faceFront(); if ((!mv || mv.dur < 3) && pos.distanceTo(SHOT.desk[0]) > .1) fly('desk', 1.8);
  let more = true, turnOf = 1; const busy = () => WINDOWS.some(w => w.line.length);
  const fill = async () => { for (let k = 1; more;) {
    const len = Math.min(...WINDOWS.map(w => w.line.length)), w = len < 2 && [0, 1, 2].map(i => WINDOWS[(k + i) % 3]).find(w => w.line.length === len), p = w && freeWalker();
    if (p) { const c = next(); if (!c) { more = false; break; } const q = {c, p, scored: bg(score(c)())}, i = w.line.length; w.line.push(q); k = WINDOWS.indexOf(w) + 1; p.rest = 'idle'; p.o.visible = true; p.at(...DOOR_IN(w), turn); p.look = w.staff; arrive(q, wayIn(w, i), 1.7); }
    await wait(p ? .75 : .3); } };
  try {
    say('Three windows are open', 'Customers line up at all three. Both models score every card.'); const filling = bg(fill());
    while (more || busy()) {
      const w = [0, 1, 2].map(i => WINDOWS[(turnOf + i) % 3]).find(w => w.line[0]?.here); if (!w) { await wait(.1); continue; }
      turnOf = WINDOWS.indexOf(w) + 1; const q = w.line[0]; clearDesk(); say(`${money(q.c.amount)} at window ${w.n}`, 'Both models will score the same card.');
      await judge(w, q.p, q.c, q.scored, true); w.line.shift(); w.staff.look = null; w.line.forEach((o, i) => moveUp(w, o, i, 1.4));
    }
    await filling; return true;
  } catch (e) { return failed(e, r); }
}

/** At window w: score the card of customer p, then approve, review or stop. quick = part of a queue: no camera moves, no chase. */
async function judge(w, p, c, scored, quick) {
    const r = run, truth = c.true_label, staff = w.staff, shot = (k, d) => quick || fly(k, d); staff.look = p; p.look = staff; cardAt(w.x); staff.play('talk'); await wait(quick ? .3 : .5);
    const {a, b, c: pcRaw} = await scored; if (r !== run) throw new Stop;
    const pc = Number.isFinite(pcRaw) ? pcRaw : (a + b) / 2;
    // the card rises, time slows
    drawCard({amt: c.amount}); card.visible = true; card.up = 0; slowW = quick ? .7 : .16; light(1, 1, 1); cardLight.intensity = .7; hooks.sound('scan'); await wait(.28);
    beams.forEach(q => { q.visible = true; q.u.p.value = 0; q.u.c.value.set('#ffd28a'); }); await wait(.16);
    GA.live = GB.live = true; GA.want = a; GB.want = b; GA.glow('#ffd28a', 1); GB.glow('#ffd28a', 1); say('Two models, one card'); await wait(.5);
    const fa = a >= cutA, fb = b >= cutB, fc = pc >= cutC;
    const chiefBlocks = ((a + b) / 2) >= ((cutA + cutB) / 2);
    const finalBlock = fa && fb ? true : fa !== fb ? chiefBlocks : false;
    const C = f => f ? '#ff4a35' : '#4fe08f';
    GA.glow(C(fa), 1.6); GB.glow(C(fb), 1.6); beams[0].u.c.value.set(C(fa)); beams[1].u.c.value.set(C(fb)); await wait(.16);
    signal.want.set(fa && fb ? '#ff2a18' : fa !== fb ? '#ffa02e' : '#4fe08f');
    slowW = 1; cardLight.intensity = 0; if (finalBlock) drawCard({amt: c.amount}, true); else card.visible = false; beams.forEach(q => q.visible = false); staff.play('idle');
    hooks.verdict(c, {a, b, chiefProb: pc, fa, fb, fc, finalBlock, chiefBlocks, cutA, cutB, cutC, cut: cutA});
    const sc = `Model A ${pct(a)} (cut ${Math.round(cutA * 100)}%), Model B ${pct(b)} (cut ${Math.round(cutB * 100)}%).`;
    if (fa && fb) {
      light(1, .9, .87, 110, 14, '#ff3020', 1); hooks.sound('alarm');
      say(truth === 0 ? 'An innocent customer is stopped' : 'Both models say fraud', sc + (truth === 0 ? ' The cut-off is too strict.' : ' Security is on the way.'));
      p.rest = 'nerv'; p.play('nerv'); grille.want = beacon.want = 1; sR.userData.want = 1; while (quick && people.guard.leaving && people.guard2.leaving) await wait(.2); const g = quick && people.guard.leaving ? people.guard2 : people.guard, g2 = people.guard2; g.leaving = null; g.at(8.2, 17.1, -turn / 2); g.o.visible = true;
      crowd.eyes = p; staff.look = p; p.look = g; g.look = p;
      if (truth !== 0 && !quick) { // the fraudster runs for the door and is cornered between two guards
        const chase = bg(walk(g, [[5.75, 17], [5.6, 13.4], [4.4, 12.4], [1.1, 12.3], [0, 12], [0, 11.3]], 3.3, 0)); await wait(1.5); card.visible = false; cardLight.intensity = 0;
        shot('desk', 1.5); await wait(.3); say('The fraudster runs for the door', sc); g2.at(0, 3.2, turn); g2.o.visible = true; g2.look = p; const block = bg(walk(g2, [[0, 8.1]], 3.1, turn)); block.then(() => { g2.pose = 'halt'; }, () => {});
        await walk(p, [[0, 9.9]], 3, 0); p.look = g2; await wait(.25); p.pose = 'surrender'; await block; await chase; g.pose = 'halt';
        hooks.sound('caught'); say(`Caught. ${money(c.amount)} stays in the bank.`, sc); await wait(1.5); beacon.want = 0; crowd.eyes = null; light(1, 1, 1);
        g.pose = null; await walk(g, [[-.42, 10.35]], 1.2, 0); p.look = null; p.pose = 'cuffed'; g.held = p; g.arm = 'L'; g.pose = 'hold'; await wait(1); g2.pose = null; p.rest = 'idle';
        g.follow = {who: p, side: -.5, back: .32}; const out = bg(walk(p, [[0, 11.8], [.8, 12.3], [4.6, 12.4], [5.6, 13.4], [5.85, 16.9], [8.8, 17.1]], 1.25)); await wait(1.1); g2.look = null; g2.follow = {who: p, side: .1, back: 1.35};
        await out; await wait(.9); for (const q of [p, g, g2]) { q.o.visible = false; q.follow = q.pose = q.look = null; } sR.userData.want = 0; settle(); return;
      }
      bg(wait(1.2)).then(() => { card.visible = false; cardLight.intensity = 0; }, () => {});
      await walk(g, [[5.75, 17], [5.6, 13.4], [4.6, 12.4], [w.x + 1.5, 12.3], [w.x + .8, 12.85]], 2.6, -turn / 2); g.held = p; g.arm = 'R'; g.pose = 'hold'; await wait(.8); p.rest = 'idle'; p.play('idle'); p.look = g.look = null; shot('desk', 2.6); g.follow = {who: p, side: .5, back: .3}; const exit = toSecurity(w);
      if (quick) { leave(p, exit, 1.4, sR, g); await wait(.4); return; }
      await walk(p, exit, 1.25); await wait(.6);
      for (const q of [p, g]) { q.o.visible = false; q.follow = q.pose = q.look = null; } sR.userData.want = grille.want = beacon.want = 0; crowd.eyes = null; light(1, 1, 1);
    } else if (fa !== fb) {
      light(1, 1, 1); hooks.sound('split');
      say('The models disagree — Manager Review', `${sc} Automated rule (mean ≥ mean cut) & Chief Model C ${pct(pc)}: ${chiefBlocks ? 'BLOCK' : 'APPROVE'}.` + (truth === 1 ? ' This one really was fraud.' : truth === 0 ? ' This customer was honest.' : ''));
      sL.userData.want = 1; hooks.sound('door'); await wait(1.6); if (quick) { leave(p, toManager(w), 1.6, sL); await wait(.3); return; } shot('desk', 2.6); await walk(p, toManager(w), 1.6); p.o.visible = false; sL.userData.want = 0; light(1, 1, 1);
    } else {
      light(1, 1, 1); hooks.sound('ok'); say('Approved by both', sc); await wait(quick ? 1.3 : 2);
      if (quick) { leave(p, wayOut(w), 1.6); if (truth === 1) { light(1, .9, .87, 110, 14, '#ff3020'); hooks.sound('missed'); say(`That was fraud. ${money(c.amount)} is gone.`, sc + ' Neither model saw it, so no alarm rang.'); await wait(2.2); } return; } shot('desk', 2.4);
      const out = bg(walk(p, wayOut(w), 1.6));
      if (truth === 1) { await wait(1.6); light(1, .9, .87, 110, 14, '#ff3020'); hooks.sound('missed'); say(`That was fraud. ${money(c.amount)} is gone.`, sc + ' Neither model saw it, so no alarm rang.'); await out; await wait(1.2); light(1, 1, 1); } else await out;
      p.o.visible = false;
    }
}
export const stop = clearStage;
export function setCuts(a, b, c = (a + b) / 2) {
  cutA = a; cutB = b; cutC = c;
  GA.cut = a; GB.cut = b;
  for (const g of [GA, GB]) { g.dial(); g.draw(g.read); }
}
export function setCut(v) { setCuts(v, v, v); }

let where = 'ext', trip = 0; // where = the room asked for; the camera may still be on its way
const dropPct = Math.round((1 - MODEL_C.fp / BASE_A.fp) * 100);
const VT = [
  [`Model A caught ${MODEL_A.tp}, Model B caught ${MODEL_B.tp}`, `Each brass locker is one of the ${FRAUDS} test frauds. Red ones got away.`],
  [`False alarms slashed: ${BASE_A.fp} → ${MODEL_A.fp} (Model A) & ${MODEL_C.fp} (Chief C)`, `One card per honest customer wrongly blocked — ${dropPct}% fewer than Paper A baseline (${BASE_A.fp}).`],
  [`Chief Model C: only ${MODEL_C.fp} false alarms (Precision ${(MODEL_C.precision * 100).toFixed(1)}%)`, `Soft-vote of XGBoost + MLP + Weighted LSTM+GRU catches ${MODEL_C.tp}/${FRAUDS} frauds with F1 ${MODEL_C.f1.toFixed(3)} (vs Paper B baseline ${BASE_B.f1.toFixed(3)}).`],
];
const VIA = {out: [P(0, 19, 2.8), P(0, 13, 2.9), P(0, 2.5, 1.9), P(0, -4, 1.5)], desk: [P(0, -5, 1.45), P(0, .5, 1.75), P(.9, 3.6, 2.0)], back: [P(0, 19, 2.75), P(0, 14.5, 3.05)], vault: [P(.5, 11.5, 3.1), P(0, 15.5, 3.1), P(0, 19, 2.65)]};
const depth = () => -pos.z, frontDoors = v => { dL.userData.want = dR.userData.want = v; };
/** Only the waypoints that still lie ahead, so a change of mind halfway never sends the camera through a wall. */
const ahead = (via, to) => via.filter(q => (-q.z - depth()) * (to + q.z) > 0 && Math.abs(-q.z - depth()) > .6);

/** Look at one of the three vault displays, walking in first if the visitor is not inside yet. */
export async function vaultStop(i, d = 2.2) {
  const me = ++trip; faceFront(); for (let k = 0; k < 3; k++) $('v-' + k).setAttribute('aria-pressed', k === i);
  if (depth() < 20) {
    say('Opening the results vault'); vWant = 1; frontDoors(0);
    if (depth() < 3) { frontDoors(1); await fly('desk', 4, ahead(VIA.desk, 6)); if (me !== trip) return; frontDoors(0); } else if (depth() < 17 && !calm) await new Promise(r => setTimeout(r, 1300));
    if (me !== trip) return; await fly('v0', depth() < 17 ? 5 : 2.5, ahead(VIA.vault, 21.7)); if (me !== trip) return; d = .6;
  }
  say(...VT[i]); await fly('v' + i, i ? Math.max(d, 1.6) : d);
}

/** Move between rooms ('ext' | 'desk' | 'vault'). Resolves on arrival, or when another move takes over. */
export async function go(k) {
  if (k === where) return; where = k; hooks.room(k); faceFront(); pace = 1; clearStage(); hooks.sound('door');
  if (k === 'vault') return vaultStop(0);
  const me = ++trip, d = depth(); vWant = 0; frontDoors(0); // both doors also stay open while the camera is near them, see step()
  if (k === 'ext') { say(''); if (d > -5) frontDoors(1); await fly('ext', d > 17 ? 6 : 4.2, ahead(VIA.out, -17.6)); }
  else { say('Who walks in?', 'Pick a customer. Both models score the same card.'); if (d < 3) { frontDoors(1); await fly('desk', 5.2, ahead(VIA.desk, 6)); } else await fly('desk', d > 17 ? 4 : 2.4, ahead(VIA.back, 6)); }
  if (me === trip) frontDoors(0);
}
/** After the last customer of a queue: alarm off, grille down, lights back to normal. */
export function settle() { crowd.on = true; grille.want = beacon.want = 0; signal.want.set('#ffc97a'); light(1, 1, 1); }

// ---------- loop
const v3 = new THREE.Vector3(), clock = new THREE.Clock(), lampM = Object.keys(cache).filter(k => /^lob(sky|warm)/.test(k)).map(k => [cache[k], cache[k].emissiveIntensity]);
function step(dt) {
  slow += (slowW - slow) * Math.min(1, dt * 6); const sdt = dt * slow * pace; now += sdt;
  for (const w of waits.filter(w => w.t <= now)) { waits.splice(waits.indexOf(w), 1); w.r === run ? w.ok() : w.no(new Stop); }
  for (const k in people) { const p = people[k]; if (!p.o.visible) continue; move(p, sdt); p.mx.update(sdt); p.finish(sdt); }
  crowd.tick(sdt); GA.tick(dt); GB.tick(dt); grille.tick(dt); beacon.tick(dt); signal.tick(dt); for (const b of beams) if (b.visible) { b.u.t.value += dt; b.u.p.value = Math.min(1, b.u.p.value + dt * 1.1); }
  if (card.visible) { card.up = Math.min(1, card.up + dt * .9); const e = ez(card.up); card.position.copy(P(card.x, 13.42, 1.3 + .85 * e)); card.rotation.set(-.06, (1 - e) * 5.2 + Math.sin(now * 5) * .12, 0); card.scale.setScalar(.35 + .85 * e); cardLight.position.copy(card.position); cardLight.position.z += .35; }
  const k = Math.min(1, dt * 3.2); tint.lob.value.lerp(mood.want, k); key.intensity += (mood.key - key.intensity) * k; const bl = mood.blink && !calm ? .62 + .38 * Math.sin(performance.now() / 260) : 1; alarm.intensity += (mood.alarm * bl - alarm.intensity) * Math.min(1, dt * 9); const lum = Math.min(1, tint.lob.value.g + .15); lampM.forEach(([m, e]) => m.emissiveIntensity = e * lum); scene.environmentIntensity = room_ === 'lob' ? .25 + .75 * lum : 1;
  for (const d of doors) { const u = d.userData, near = (d === dL || d === dR) && pos.z > -3 && pos.z < 6; u.open += ((near ? 1 : u.want) - u.open) * Math.min(1, dt * (near ? 5 : 2)); d.rotation.y = u.base + u.dir * u.open * 1.5; } vOpen += ((pos.z < -16.5 ? 1 : vWant) - vOpen) * Math.min(1, dt * 1.25); vd.rotation.y = ez(Math.max(0, (vOpen - .12) / .88)) * 1.95; wheel.rotation.z = -vOpen * 7;
  if (mv) { mv.t = Math.min(1, mv.t + dt / mv.dur); const e = ez(mv.t); mv.c.getPoint(e, pos); look.lerpVectors(mv.l0, mv.l1, ez(Math.min(1, mv.t * 1.15))); if (mv.t >= 1) { const d = mv.done; mv = null; d(); } }
  for (const k of held) { yw += ARROWS[k][0] * dt * 1.25; pw = tilt(pw + ARROWS[k][1] * dt * .8); }
  yaw += (yw - yaw) * Math.min(1, dt * 6); pit += (pw - pit) * Math.min(1, dt * 6); cam.position.copy(pos); if (!calm) { const s = performance.now() / 1000; cam.position.x += Math.sin(s * .5) * .025; cam.position.y += Math.sin(s * .37) * .015; } v3.subVectors(look, pos); const len = v3.length(), sph = new THREE.Spherical().setFromVector3(v3); sph.theta += yaw; sph.phi = THREE.MathUtils.clamp(sph.phi + -pit, .4, 2.6); v3.setFromSpherical(sph).add(cam.position); cam.lookAt(v3); const back = (v3.z - cam.position.z) > .45 * len; // facing the street
  const dz = -pos.z; setRoom(dz < 0 ? 'ext' : dz < 20.2 ? 'lob' : 'vau'); const out = dz < .3, doorOpen = dL.userData.open > .02 || back; mirOut.visible = out; street.tick(dt, out || doorOpen, !!mv); mirIn.visible = !out || doorOpen; zone(['ext', 'efl'], out || doorOpen); zone(['lob', 'flo'], true); const inV = vOpen > .02 || dz > 19; zone(['vau', 'vfl'], inV); vaultStuff.visible = inV; vd.visible = gaugesOn = dz < 21 || !!mv; GA.g.visible = GB.g.visible = gaugesOn;
}
let paused = false, gaugesOn = true, tick = 0;
export const pause = v => { paused = v; };
// Quality steps, best first. The bank starts in the middle and moves to whatever this computer can draw smoothly.
const STEPS = [{pr: 1.5, aa: 4, bloom: 1, mirror: 1}, {pr: 1, aa: 4, bloom: 1, mirror: 2}, {pr: 1, aa: 2, bloom: 1, mirror: 3}, {pr: .85, aa: 2, bloom: 1, mirror: 3}, {pr: .7, aa: 0, bloom: 0, mirror: 3}];
let level = 1, times = [], ceiling = 0, settled = 0;
function quality(n) {
  level = n; const q = STEPS[n]; R.setPixelRatio(Math.min(devicePixelRatio, q.pr)); bloom.enabled = !!q.bloom; mirIn.every = mirOut.every = q.mirror; street.density([1, 1, .8, .6, .4][n]);
  for (const t of [comp.renderTarget1, comp.renderTarget2]) if (t.samples !== q.aa) { t.samples = q.aa; t.dispose(); } size(); times = []; settled = performance.now();
}
function watch(ms) {
  if (ms > 400 || performance.now() - settled < 600) return; times.push(ms); if (times.length < 40) return;
  const mid = times.sort((a, b) => a - b)[20]; times = [];
  if (mid > 21 && level < STEPS.length - 1) { ceiling = level + 1; quality(mid > 45 ? Math.min(level + 2, STEPS.length - 1) : level + 1); } else if (mid < 17.5 && level > ceiling && performance.now() - settled > 6000) quality(level - 1);
}
let lastT = 0;
function frame(t) { requestAnimationFrame(frame); const dt = Math.min(.1, clock.getDelta()); if (paused) { lastT = 0; return; } if (lastT) watch(t - lastT); lastT = t; step(dt); R.shadowMap.needsUpdate = tick++ % 2 === 0; comp.render(); }
// The graphics driver can drop the page, mostly on small laptops.
R.domElement.addEventListener('webglcontextlost', () => { paused = true; hooks.lost(); });
R.shadowMap.autoUpdate = false; quality(1);
for (const w of WINDOWS) if (w.side) { regular(w, true); w.next = 2 + Math.random() * 3; }
requestAnimationFrame(frame);
// Cars arrive after the bank is on screen, so they never delay the start.
if (!calm) gl.loadAsync('./bank/cars.glb').then(async c => {
  street.addCars(c.scene); const show = v => street.cars.forEach(x => { x.o.visible = v; }); show(true);
  R.setRenderTarget(rt); const ready = R.compileAsync(scene, cam); R.setRenderTarget(null); show(false); await ready; street.ready = true;
}).catch(e => console.warn('No cars today:', e.message));
// Three more customers join once the bank is open.
function upload(o) { o.traverse(m => { if (m.isMesh) for (const t of [m.material.map, m.material.normalMap]) if (t) R.initTexture(t); }); }
for (const g of folk) if (g.scene) upload(g.scene); // the list ends with the two fonts
for (const [k, sex] of [['f14', 'f'], ['m8', 'm'], ['m10', 'm']]) gl.loadAsync(`./bank/${k}.glb`).then(g => { upload(g.scene); people[k] = new Person(g, sex, sex === 'f' ? 'f_walk' : 'g_walk'); people[k].kin = g; WALKERS.unshift(k); }).catch(e => console.warn('Customer stays at home:', e.message));
