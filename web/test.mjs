// Lo ejecuta test_parity.py con un fixture generado en Python: node web/test.mjs <fixture.json>
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { analyze, ascent, checkText, countReps, mlp, poseFeatures, report, track } from './analysis.js';

const fx = JSON.parse(readFileSync(process.argv[2], 'utf8'));
const kp = fx.kp.map(f => (f[0][0] == null ? null : f));
poseFeatures(kp, fx.equip).forEach((v, i) =>
  assert.ok(Math.abs(v - fx.features[i]) < 1e-4, `feature ${i}: JS ${v} vs Python ${fx.features[i]}`));
fx.xs.forEach((x, i) => assert.equal(mlp(fx.mlp, x), fx.preds[i], `predicción ${i}`));

const wave = (reps, phase) => Array.from({ length: reps * 20 }, (_, i) => Math.cos((2 * Math.PI * i) / 20 + phase));
assert.equal(countReps(wave(5, 0)).length, 5, 'empieza arriba, como una sentadilla');
assert.equal(countReps(wave(5, Math.PI)).length, 5, 'empieza abajo, como un peso muerto');
assert.equal(countReps(wave(5, 0).map((v, i) => (i % 7 ? v : null))).length, 5, 'frames sin pose');
assert.equal(countReps(Array.from({ length: 100 }, () => Math.random() * 0.01)).length, 0, 'quieto');

// De punta a punta: 8 sentadillas de 2 s que suben y bajan la cadera; la última no baja de la rodilla.
const squat = Array.from({ length: 160 }, (_, i) => {
  const depth = i >= 140 ? 0.95 : 1.2, hipY = 300 + 60 * depth * (1 - Math.cos((2 * Math.PI * i) / 20)) / 2;
  const f = Array.from({ length: 33 }, () => [200, 200]);
  f[11] = f[12] = [200, hipY - 100]; f[23] = f[24] = [200, hipY]; f[25] = f[26] = [230, 360];
  return f;
});
const [b] = analyze(squat, Array(8).fill('back squat'));
assert.equal(b.reps, 8);
const rp = report([b], Array(8).fill(0.5));
assert.equal(rp[0].items[0][0], '8 reps');
assert.ok(JSON.stringify(rp).includes('bien en 7 de 8; falla en R8.'));
assert.equal(checkText('depth', -0.2), 'cadera 10 cm sobre la rodilla');
assert.equal(checkText('lockout', 158.4), '158°, pide 165°');
// Cadera que sube 10 px por frame con un torso de 100 px (0,5 m): 10 px × 0,005 m/px × 10 fps = 0,5 m/s hacia arriba.
const up = Array.from({ length: 10 }, (_, i) => {
  const f = Array.from({ length: 33 }, () => [200, 200]);
  f[11] = f[12] = [200, 400 - 10 * i]; f[23] = f[24] = [200, 500 - 10 * i];
  return f;
});
const { pts } = track(up, [], 'back squat');
assert.ok(Math.abs(pts[5].v - 0.5) < 1e-9, `velocidad ${pts[5].v}`);
assert.equal(pts[0].v, null, 'sin vecinos no hay velocidad');
const rise = [100, 80, 60, 40, 20, 20, 19, 20, 20].map((y, i) => ({ t: i / 10, y }));
assert.equal(ascent(rise, { abajo: 0, t: 0.8 }).at(-1).t, 0.4, 'la subida acaba al llegar arriba, no tras el descanso');
const few = [0, 4].map(i => ({ i, x: 0, y: 0, d: 100 }));
assert.equal(track(up, few, 'back squat').source, 'la cadera', 'discos sueltos no cuentan como barra');
console.log('web ok');
