// Funciones puras de WodVi. poseFeatures y mlp replican wod.py y sklearn; test_parity.py vigila que no se separen.
// Puntos de MediaPipe Pose: 0 nariz, 11/12 hombros, 13/14 codos, 15/16 muñecas, 23/24 caderas, 25/26 rodillas,
// 27/28 tobillos (izquierda impar, derecha +1). Coordenadas en píxeles, y hacia abajo.
export const POSE_FPS = 10, WIN = 20; // ventana de 2 s, igual que wod.py

const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const std = a => { const m = mean(a); return Math.sqrt(mean(a.map(v => (v - m) ** 2))); };
const median = a => {
  const s = [...a].sort((x, y) => x - y), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const mid = (f, a, b) => [(f[a][0] + f[b][0]) / 2, (f[a][1] + f[b][1]) / 2];
const torso = f => { const h = mid(f, 23, 24), s = mid(f, 11, 12); return Math.hypot(s[0] - h[0], s[1] - h[1]); };
const angle = (f, a, b, c) => {
  const u = [f[a][0] - f[b][0], f[a][1] - f[b][1]], v = [f[c][0] - f[b][0], f[c][1] - f[b][1]];
  const cos = (u[0] * v[0] + u[1] * v[1]) / (Math.hypot(...u) * Math.hypot(...v));
  return Math.acos(Math.max(-1, Math.min(1, cos))) * 180 / Math.PI;
};
// ponytail: media de los dos lados; de lado el brazo lejano sale peor. Usar la visibilidad de MediaPipe si molesta.
const both = (f, a, b, c) => (angle(f, a, b, c) + angle(f, a + 1, b + 1, c + 1)) / 2;

export function poseFeatures(kp, equip) {
  const fr = kp.filter(Boolean);
  if (fr.length < kp.length / 2) return null;
  const hips = fr.map(f => mid(f, 23, 24));
  const cx = mean(hips.map(h => h[0])), cy = mean(hips.map(h => h[1])), sc = median(fr.map(torso));
  const z = fr.map(f => f.flatMap(([x, y]) => [(x - cx) / sc, (y - cy) / sc]));
  const cols = z[0].map((_, j) => z.map(r => r[j]));
  return [...cols.map(mean), ...cols.map(std), ...cols.map(c => Math.min(...c)), ...cols.map(c => Math.max(...c)),
    ...equip];
}

export function mlp(m, x) {
  let h = x.map((v, i) => (v - m.mean[i]) / m.scale[i]);
  m.layers.forEach(({ W, b }, k) => {
    h = b.map((bj, j) => h.reduce((s, v, i) => s + v * W[i][j], bj));
    if (k < m.layers.length - 1) h = h.map(v => Math.max(0, v));
  });
  return m.classes[h.indexOf(Math.max(...h))];
}

// Señal por frame, mayor = arriba. Una rep es pasar por abajo y volver arriba (sirve empiece arriba o abajo).
export function countReps(sig, minRange = 0.2) {
  const v = sig.filter(x => x != null).sort((a, b) => a - b);
  if (v.length < 5) return [];
  const lo = v[Math.floor(0.1 * (v.length - 1))], hi = v[Math.floor(0.9 * (v.length - 1))];
  if (hi - lo < minRange) return [];
  const up = lo + 0.7 * (hi - lo), down = lo + 0.3 * (hi - lo), reps = [];
  let zone = null, b = -1, t = -1;
  sig.forEach((x, i) => {
    if (x == null) return;
    if (zone !== 'down' && x <= down) {
      if (b >= 0 && t >= 0) reps.push({ bottom: b, top: t });
      zone = 'down'; b = i; t = -1;
    } else if (zone !== 'up' && x >= up) {
      zone = 'up'; if (b >= 0) t = i;
    } else if (zone === 'down' && x < sig[b]) b = i;
    else if (zone === 'up' && t >= 0 && x > sig[t]) t = i;
  });
  if (b >= 0 && t >= 0) reps.push({ bottom: b, top: t });
  return reps;
}

const SIG = {
  hip: f => -mid(f, 23, 24)[1], wrist: f => -mid(f, 15, 16)[1], shoulder: f => -mid(f, 11, 12)[1],
  nose: f => -f[0][1], ankle: f => -mid(f, 27, 28)[1], hipX: f => mid(f, 23, 24)[0], knee: f => -f[25][1],
};
// Umbrales pensados para grabar de lado: son el mando de calibración con vídeos reales.
export const THRESH = { depth: 0, lockout: 165, hipExt: 170, chinOver: 0, fullHang: 160, toesToBar: -0.15 };
const CHECKS = { // [fase de la rep, valor]; ok si valor >= THRESH
  depth: ['bottom', (f, sc) => (mid(f, 23, 24)[1] - mid(f, 25, 26)[1]) / sc], // cadera bajo rodilla
  lockout: ['top', f => both(f, 11, 13, 15)], // ángulo de codo
  hipExt: ['top', f => both(f, 11, 23, 25)], // ángulo hombro-cadera-rodilla
  chinOver: ['top', (f, sc) => (mid(f, 15, 16)[1] - f[0][1]) / sc], // nariz sobre las manos
  fullHang: ['bottom', f => both(f, 11, 13, 15)],
  toesToBar: ['top', (f, sc) => (mid(f, 15, 16)[1] - mid(f, 27, 28)[1]) / sc], // tobillos a la altura de las manos
};
export const CHECK_NAMES = {
  depth: 'Profundidad (cadera bajo rodilla)', lockout: 'Bloqueo de codos', hipExt: 'Extensión de cadera',
  chinOver: 'Barbilla sobre la barra', fullHang: 'Brazos extendidos abajo', toesToBar: 'Pies a la barra',
};
const L = ['wrist', ['lockout']], H = ['shoulder', ['hipExt']], SQ = ['hip', ['depth']], PU = ['nose', ['chinOver', 'fullHang']];
const C = ['hip', []], UP = ['nose', ['lockout']];
export const MOVES = {
  snatch: L, 'power snatch': L, clean: H, 'power clean': H, jerk: L, 'clean and jerk': L, deadlift: H,
  'back squat': SQ, 'front squat': SQ, 'overhead squat': ['hip', ['depth', 'lockout']], thruster: SQ,
  'push press': L, 'strict press': L,
  'pull-up': PU, 'chest-to-bar': PU, 'toes-to-bar': ['ankle', ['toesToBar']], 'bar muscle-up': UP,
  'ring muscle-up': UP, 'handstand push-up': UP, 'handstand walk': C, 'ring dip': UP, 'rope climb': C, pistol: SQ,
  'double-under': C, burpee: C, 'box jump': C,
  run: C, row: ['hipX', []], ski: ['wrist', []], bike: ['knee', []], 'sled push': C, 'sled pull': C,
  'burpee broad jump': C, 'farmers carry': C, 'sandbag lunge': C, 'wall ball': SQ, 'kettlebell swing': ['wrist', ['hipExt']],
  'dumbbell snatch': L,
};
const CYCLIC = new Set(['run', 'row', 'ski', 'bike', 'sled push', 'sled pull', 'farmers carry', 'handstand walk', 'rope climb']);
const BAR = new Set(['snatch', 'power snatch', 'clean', 'power clean', 'jerk', 'clean and jerk', 'deadlift', 'back squat',
  'front squat', 'overhead squat', 'thruster', 'push press', 'strict press']);

export function segments(labels) {
  // ponytail: voto de 3 ventanas para que una ventana suelta no parta un bloque
  const sm = labels.map((l, i) => labels[i - 1] != null && labels[i - 1] === labels[i + 1] ? labels[i - 1] : l);
  const out = [];
  sm.forEach((move, i) => {
    const last = out.at(-1);
    if (last && last.move === move) last.to = i + 1;
    else out.push({ move, from: i, to: i + 1 });
  });
  return out.filter(b => MOVES[b.move]);
}

const r1 = x => x == null || Number.isNaN(x) ? null : Math.round(x * 10) / 10;
const thirds = a => a.length >= 6 ? [r1(mean(a.slice(0, a.length / 3 | 0))), r1(mean(a.slice(-(a.length / 3 | 0))))] : null;

// kp: un frame por 1/POSE_FPS s (null si no hay pose). labels: movimiento por ventana. plates: [{i, x, d}] del detector.
export function analyze(kp, labels, plates) {
  return segments(labels).flatMap(({ move, from, to }) => {
    const i0 = from * WIN, fr = kp.slice(i0, to * WIN), valid = fr.filter(Boolean);
    if (valid.length < fr.length / 2) return [];
    const sc = median(valid.map(torso)), [sig, checks] = MOVES[move];
    const reps = countReps(fr.map(f => f && SIG[sig](f) / sc)).map(({ bottom, top }) => ({
      t: (i0 + top) / POSE_FPS,
      checks: Object.fromEntries(checks.map(c => {
        const [phase, fn] = CHECKS[c], v = fn(fr[phase === 'top' ? top : bottom], sc);
        return [c, { value: r1(v), ok: v >= THRESH[c] }];
      })),
    }));
    const secs = reps.slice(1).map((r, i) => r.t - reps[i].t);
    const block = { movimiento: move, desde_s: from * WIN / POSE_FPS, hasta_s: to * WIN / POSE_FPS };
    if (CYCLIC.has(move)) block.ciclos_por_min = r1(reps.length / ((to - from) * WIN / POSE_FPS / 60));
    else block.reps = reps.length;
    block.s_por_rep = secs.length ? r1(mean(secs)) : null;
    block.tecnica = Object.fromEntries(checks.map(c => [CHECK_NAMES[c], {
      ok: reps.filter(r => r.checks[c].ok).length, de: reps.length,
      fallan_reps: reps.flatMap((r, k) => r.checks[c].ok ? [] : [k + 1]),
    }]));
    block.fatiga_primer_vs_ultimo_tercio = reps.length >= 6 ? {
      'Segundos por rep': thirds(secs),
      ...Object.fromEntries(checks.map(c => [CHECK_NAMES[c], thirds(reps.map(r => r.checks[c].value))])),
    } : null;
    const p = plates.filter(q => q.i >= i0 && q.i < to * WIN);
    if (BAR.has(move) && p.length >= 3) {
      const xs = p.map(q => q.x);
      block.barra_desvio_horizontal_en_discos = r1((Math.max(...xs) - Math.min(...xs)) / median(p.map(q => q.d)));
    }
    return [block];
  });
}

const mmss = s => `${s / 60 | 0}:${String(Math.round(s % 60)).padStart(2, '0')}`;
const n = x => String(x).replace('.', ',');
export function reportTemplate(blocks) {
  if (!blocks.length) return 'No he reconocido ningún ejercicio. Prueba a grabar de lado y con el cuerpo entero.';
  return blocks.map(b => {
    const lines = [`${b.movimiento} · ${mmss(b.desde_s)}–${mmss(b.hasta_s)}`];
    lines.push(b.reps != null ? `  ${b.reps} reps${b.s_por_rep ? ` · ${n(b.s_por_rep)} s por rep` : ''}`
      : `  ${n(b.ciclos_por_min)} ciclos por minuto`);
    for (const [name, t] of Object.entries(b.tecnica))
      lines.push(`  ${name}: ${t.ok}/${t.de} bien${t.fallan_reps.length ? ` (fallan ${t.fallan_reps.join(', ')})` : ''}`);
    const f = b.fatiga_primer_vs_ultimo_tercio;
    if (f) for (const [name, v] of Object.entries(f)) if (v) lines.push(`  Fatiga, ${name}: ${n(v[0])} → ${n(v[1])}`);
    if (b.barra_desvio_horizontal_en_discos != null)
      lines.push(`  La barra se desplaza ${n(b.barra_desvio_horizontal_en_discos)} diámetros de disco en horizontal`);
    return lines.join('\n');
  }).join('\n\n');
}
