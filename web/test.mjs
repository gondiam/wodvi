// Lo ejecuta test_parity.py con un fixture generado en Python: node web/test.mjs <fixture.json>
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { analyze, countReps, mlp, poseFeatures, reportTemplate } from './analysis.js';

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
const [b] = analyze(squat, Array(8).fill('back squat'), []);
assert.equal(b.reps, 8);
assert.deepEqual(b.tecnica['Profundidad (cadera bajo rodilla)'].fallan_reps, [8]);
assert.ok(reportTemplate([b]).includes('8 reps'));
console.log('web ok');
