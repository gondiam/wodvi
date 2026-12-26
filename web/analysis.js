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
export const both = (f, a, b, c) => (angle(f, a, b, c) + angle(f, a + 1, b + 1, c + 1)) / 2;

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
export const BAR = new Set(['snatch', 'power snatch', 'clean', 'power clean', 'jerk', 'clean and jerk', 'deadlift', 'back squat',
  'front squat', 'overhead squat', 'thruster', 'push press', 'strict press']);

// Punto que sigue el vídeo: el disco si el detector lo ve, si no la parte del cuerpo con la que se cuentan las reps.
const POINT = { hip: [23, 24], wrist: [15, 16], shoulder: [11, 12], nose: [0, 0], ankle: [27, 28], hipX: [23, 24], knee: [25, 25] };
const POINT_NAME = { hip: 'la cadera', wrist: 'las muñecas', shoulder: 'los hombros', nose: 'la cabeza', ankle: 'los pies', hipX: 'la cadera', knee: 'la rodilla' };
const PLATE_M = 0.45, TORSO_M = 0.5; // disco olímpico de 45 cm; ponytail: torso adulto ~0,5 m, la velocidad sin disco es aproximada
// Valor de un check para leer. Las distancias van en torsos y se pasan a cm con ese mismo torso de ~0,5 m.
const WHERE = { depth: ['cadera', 'bajo', 'sobre', 'la rodilla'], chinOver: ['nariz', 'sobre', 'bajo', 'las manos'],
  toesToBar: ['pies', 'sobre', 'bajo', 'las manos'] };
export const checkText = (c, v) => !WHERE[c] ? `${Math.round(v)}°, pide ${THRESH[c]}°`
  : `${WHERE[c][0]} ${Math.abs(Math.round(v * TORSO_M * 100))} cm ${v >= 0 ? WHERE[c][1] : WHERE[c][2]} ${WHERE[c][3]}`;

// Trayectoria y velocidad vertical en m/s (+ hacia arriba), por diferencia central sobre ~0,4 s.
export function track(kp, plates, move) {
  // el disco solo si sale en al menos la mitad de los frames del detector (5 fps): sueltos suelen ser mancuernas
  const sig = MOVES[move]?.[0] ?? 'hip', disc = BAR.has(move) && plates.length >= Math.max(10, kp.length / 4);
  const pts = disc ? plates.map(({ i, x, y }) => ({ i, x, y }))
    : kp.flatMap((f, i) => f ? [{ i, x: mid(f, ...POINT[sig])[0], y: mid(f, ...POINT[sig])[1] }] : []);
  const valid = kp.filter(Boolean);
  const mpp = disc ? PLATE_M / median(plates.map(p => p.d)) : valid.length ? TORSO_M / median(valid.map(torso)) : 0;
  const s = disc ? 1 : 2; // el disco va a 5 fps y la pose a 10: los dos vecinos quedan a ~0,2 s
  return {
    source: disc ? 'el disco' : POINT_NAME[sig], mpp,
    pts: pts.map((p, k) => {
      const a = pts[k - s], b = pts[k + s];
      const v = a && b && b.i - a.i <= 3 * s * (disc ? 2 : 1) ? (a.y - b.y) * mpp / ((b.i - a.i) / POSE_FPS) : null;
      return { t: p.i / POSE_FPS, x: p.x, y: p.y, v };
    }),
  };
}

// Subida de una rep: desde que el punto seguido arranca hasta su primera parada pasada la mitad del recorrido (arriba en
// una sentadilla, en la recepción en una arrancada), así no entran ni la barra quieta en el suelo ni el levantarse después.
// Su velocidad media es recorrido entre tiempo del 2 % al 98 % de la subida, con los cruces interpolados entre muestras:
// la media de la velocidad de cada muestra metía la barra parada de los extremos y salía un 10-15 % baja.
export function ascent(pts, r, mpp) {
  const seg = pts.filter(p => p.t >= r.abajo && p.t <= r.t), none = { up: seg, v: null };
  if (seg.length < 3) return none;
  const lo = Math.max(...seg.map(p => p.y)), hi = Math.min(...seg.map(p => p.y)); // y hacia abajo
  const e = seg.findIndex((p, k) => lo - p.y >= 0.5 * (lo - hi) && (seg[k + 1]?.y ?? Infinity) >= p.y);
  const bot = Math.max(...seg.slice(0, e + 1).map(p => p.y)), R = bot - seg[e].y;
  const yA = bot - 0.02 * R, yB = seg[e].y + 0.02 * R;
  const a = seg.slice(0, e + 1).findLastIndex(p => p.y >= yA), b = seg.findIndex((p, k) => k > a && p.y <= yB);
  if (!(R > 0) || b <= a) return none;
  const at = (p, q, y) => p.t + ((q.t - p.t) * (p.y - y)) / (p.y - q.y); // instante en que cruza y, entre dos muestras
  return { up: seg.slice(a, e + 1), v: ((yA - yB) * mpp) / (at(seg[b - 1], seg[b], yB) - at(seg[a], seg[a + 1], yA)) };
}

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

// kp: un frame por 1/POSE_FPS s (null si no hay pose). labels: movimiento por ventana.
export function analyze(kp, labels) {
  return segments(labels).flatMap(({ move, from, to }) => {
    const i0 = from * WIN, fr = kp.slice(i0, to * WIN), valid = fr.filter(Boolean);
    if (valid.length < fr.length / 2) return [];
    const sc = median(valid.map(torso)), [sig, checks] = MOVES[move];
    const reps = countReps(fr.map(f => f && SIG[sig](f) / sc)).map(({ bottom, top }) => ({
      t: (i0 + top) / POSE_FPS, abajo: (i0 + bottom) / POSE_FPS,
      checks: Object.fromEntries(checks.map(c => {
        const [phase, fn] = CHECKS[c], v = fn(fr[phase === 'top' ? top : bottom], sc);
        return [c, { value: v, ok: v >= THRESH[c] }];
      })),
    }));
    const secs = reps.slice(1).map((r, i) => r.t - reps[i].t);
    const block = { movimiento: move, desde_s: from * WIN / POSE_FPS, hasta_s: to * WIN / POSE_FPS, reps_detalle: reps };
    if (CYCLIC.has(move)) block.ciclos_por_min = r1(reps.length / ((to - from) * WIN / POSE_FPS / 60));
    else block.reps = reps.length;
    block.s_por_rep = secs.length ? r1(mean(secs)) : null;
    return [block];
  });
}

const mmss = s => `${s / 60 | 0}:${String(Math.round(s % 60)).padStart(2, '0')}`;
const n = x => String(x).replace('.', ',');
const some = a => a.length <= 6 ? a.join(', ') : `${a.slice(0, 5).join(', ')} y ${a.length - 5} más`;
export const TIPS = {
  depth: 'Baja hasta que la cadera quede por debajo de la rodilla. Si no llegas, quita peso o trabaja la movilidad de tobillo y cadera.',
  lockout: 'Arriba, estira los codos del todo y aguanta un instante antes de bajar.',
  hipExt: 'Acaba cada rep con la cadera abierta del todo: glúteos apretados y el cuerpo en línea.',
  chinOver: 'Sube hasta que la barbilla pase por encima de la barra.',
  fullHang: 'Abajo, estira los brazos del todo antes de empezar la siguiente.',
  toesToBar: 'Lleva los pies hasta la barra: compacta el abdomen y aprovecha el balanceo.',
};

// Reporte para leer: frases fijas a partir de las cifras, así no inventa nada (Gemma 1B se repetía e inventaba).
// Una sección por ejercicio, juntando sus tramos; las reps se numeran como en la tabla.
// vUp: velocidad media de subida de cada rep, en el orden de la tabla. Devuelve [{ title, items: [[negrita, texto]] }].
export function report(blocks, vUp = []) {
  const all = blocks.flatMap(b => b.reps_detalle), R = r => `R${all.indexOf(r) + 1}`, tips = new Set(), out = [];
  for (const [move, bs] of Map.groupBy(blocks, b => b.movimiento)) {
    const reps = bs.flatMap(b => b.reps_detalle), items = [];
    if (!reps.length) continue;
    const dur = bs.reduce((s, b) => s + b.hasta_s - b.desde_s, 0);
    const secs = bs.flatMap(b => b.reps_detalle.slice(1).map((r, k) => r.t - b.reps_detalle[k].t));
    const unit = CYCLIC.has(move) ? 'ciclo' : 'rep', count = `${reps.length} ${unit}${reps.length === 1 ? '' : 's'}`;
    items.push(CYCLIC.has(move) ? [count, `en ${mmss(dur)}, ${n(r1(reps.length / dur * 60))} por minuto.`]
      : [count, `en ${mmss(dur)}${secs.length ? `, una cada ${n(r1(mean(secs)))} s` : ''}.`]);
    const pace = thirds(secs);
    if (pace) {
      const p = Math.round((pace[1] / pace[0] - 1) * 100);
      items.push(['Ritmo:', `${n(pace[0])} s por ${unit} al principio y ${n(pace[1])} s al final` +
        (Math.abs(p) < 10 ? ', sin apenas cambio.' : ` (${Math.abs(p)} % más ${p > 0 ? 'lento' : 'rápido'}).`)]);
      if (p >= 15) tips.add('Pierdes ritmo al final: parte la serie en bloques más cortos desde el principio, antes de que llegue la fatiga.');
    }
    const v = reps.map(r => vUp[all.indexOf(r)]).filter(x => x != null), k3 = v.length / 3 | 0;
    if (v.length) {
      const loss = k3 >= 2 ? Math.round((1 - mean(v.slice(-k3)) / mean(v.slice(0, k3))) * 100) : null;
      items.push(['Velocidad de subida:', `${n(mean(v).toFixed(2))} m/s de media` + (loss == null ? '.'
        : Math.abs(loss) < 10 ? ', se mantiene de principio a fin.' : `; ${loss > 0 ? 'cae' : 'sube'} un ${Math.abs(loss)} % del primer al último tercio.`)]);
      if (loss >= 20) tips.add('La velocidad cae más de un 20 %: si entrenas fuerza o potencia, ese es buen momento para cortar la serie.');
    }
    for (const c of Object.keys(reps[0].checks)) {
      const good = [], bad = [];
      for (const r of reps) (r.checks[c].ok ? good : bad).push(R(r));
      items.push([`${CHECK_NAMES[c]}:`, !bad.length ? `bien en ${reps.length === 1 ? 'la rep' : 'todas'}.`
        : !good.length ? `falla en ${reps.length === 1 ? 'la rep' : 'todas'}.`
        : good.length < bad.length ? `bien solo en ${good.length} de ${reps.length} (${some(good)}).`
        : `bien en ${good.length} de ${reps.length}; falla en ${some(bad)}.`]);
      if (bad.length > reps.length / 5) tips.add(TIPS[c]);
      if (bad.length > reps.length / 2) tips.add('Si fallan casi todas, revisa el ángulo: las comprobaciones cuentan con que grabes de lado y con el cuerpo entero.');
    }
    out.push({ title: move[0].toUpperCase() + move.slice(1) + (bs.length === 1 ? ` · ${mmss(bs[0].desde_s)}–${mmss(bs[0].hasta_s)}` : ''), items });
  }
  if (!out.length) return [{ title: 'Sin ejercicio reconocido',
    items: [['', 'Prueba a grabar de lado, con el cuerpo entero en el plano y el móvil apoyado.']] }];
  const auto = out.length > 1 ? ['Si hiciste un solo ejercicio, elígelo antes de subir el vídeo: la detección automática todavía se equivoca a menudo.'] : [];
  const todo = [...auto, ...tips];
  return [...out, { title: 'Qué trabajar', items: (todo.length ? todo : ['Nada que corregir en lo que se puede medir en este vídeo.']).map(t => ['', t]) }];
}
