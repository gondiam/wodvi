import { BAR, CHECK_NAMES, MOVES, POSE_FPS, TIPS, WIN, analyze, ascent, both, checkText, mlp, poseFeatures, report, track } from './analysis.js';

const CDN = 'https://cdn.jsdelivr.net/npm/';
const VISION = CDN + '@mediapipe/tasks-vision@1.3.0';
const ORT = CDN + 'onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs';
const POSE_URL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task';
const DET_THRESHOLD = 0.5;
const HEAT = [[188, 55, 84], [243, 120, 25], [246, 215, 70]]; // inferno 0,5–0,9: el tramo oscuro no se ve sobre vídeo
const SIDE = { c: 'rgba(255,255,255,.85)', l: 'rgba(196,181,253,.9)', r: 'rgba(125,211,252,.9)' }; // centro, izquierda, derecha
const ink = ([r, g, b]) => (0.299 * r + 0.587 * g + 0.114 * b) / 255 > 0.55 ? '#0b0e11' : '#fff'; // texto legible sobre ese color
// ángulos en directo, con el mismo número en el esqueleto y en el panel
const JOINTS = [['Rodilla', 23, 25, 27], ['Cadera', 11, 23, 25], ['Codo', 11, 13, 15]];
const SKELETON = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28]];

const $ = id => document.getElementById(id);
const say = t => { $('status').textContent = t; };
const set = (id, s) => { if ($(id).textContent !== s) $(id).textContent = s; }; // solo toca el DOM si cambia
const show = id => { for (const s of ['home', 'busy', 'result']) $(s).hidden = s !== id; };
const h = (tag, props, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const num = (x, d = 1) => x == null || Number.isNaN(x) ? '–' : x.toFixed(d).replace('.', ',');
const clock = t => `${t / 60 | 0}:${num(t % 60).padStart(4, '0')}`;
const avg = a => a.length ? a.reduce((s, v) => s + v, 0) / a.length : null;
// Solo para dibujar: media móvil de ±0,2 s, porque la pose tiembla unos píxeles por frame y la trayectoria salía en
// zigzag. La velocidad se calcula antes, con los puntos sin suavizar.
const smooth = ps => ps.map((p, k) => {
  const n = ps.slice(Math.max(0, k - 2), k + 3).filter(q => Math.abs(q.t - p.t) <= 0.2 + 1e-9);
  return { ...p, x: avg(n.map(q => q.x)), y: avg(n.map(q => q.y)) };
});
const lerp = (a, b, f) => a + (b - a) * f;

async function run(file) {
  show('busy');
  $('prog').removeAttribute('value');
  say('Cargando modelos…');
  // El clasificador acierta poco en vídeos nuevos (train.py lo mide), así que por defecto el usuario dice el ejercicio.
  // El detector solo hace falta para clasificar o para la barra: sin él el análisis va mucho más rápido.
  const move = $('move').value, needDet = !move || BAR.has(move);
  const meta = await (await fetch('models/meta.json')).json();
  const { FilesetResolver, PoseLandmarker } = await import(VISION + '/vision_bundle.mjs');
  const ort = needDet && await import(ORT);
  const pose = await PoseLandmarker.createFromOptions(await FilesetResolver.forVisionTasks(VISION + '/wasm'), {
    baseOptions: { modelAssetPath: POSE_URL, delegate: 'GPU' }, runningMode: 'VIDEO', numPoses: 1,
  });
  // ?v= cambia con cada entrenamiento, así el service worker no sirve un detector viejo
  const det = needDet && await ort.InferenceSession.create(`models/detector.onnx?v=${meta.version}`,
    { executionProviders: ['webgpu', 'wasm'] });

  const url = URL.createObjectURL(file); // lo usa luego el reproductor
  const v = Object.assign(document.createElement('video'), { muted: true, playsInline: true, preload: 'auto', src: url });
  // loadedmetadata y no loadeddata: Safari en iPhone no carga ningún fotograma hasta el primer salto y se quedaba aquí
  await new Promise((ok, ko) => { v.onloadedmetadata = ok; v.onerror = () => ko(new Error('no puedo leer el vídeo')); });
  const s = Math.min(1, 640 / Math.max(v.videoWidth, v.videoHeight));
  const c = Object.assign(document.createElement('canvas'),
    { width: Math.round(v.videoWidth * s), height: Math.round(v.videoHeight * s) });
  const ctx = c.getContext('2d', { willReadFrequently: true });

  const kp = [], seen = [], plates = [], n = Math.floor(v.duration * POSE_FPS);
  for (let i = 0; i < n; i++) {
    v.currentTime = i / POSE_FPS;
    await new Promise(r => { v.onseeked = r; });
    ctx.drawImage(v, 0, 0, c.width, c.height);
    const lm = pose.detectForVideo(c, (i * 1000) / POSE_FPS).landmarks[0];
    kp.push(lm ? lm.map(p => [p.x * c.width, p.y * c.height]) : null);
    if (det && i % 2 === 0) { // detector a 5 fps; ponytail: trayectoria de barra gruesa, subir fps en bloques de barra si hace falta
      const boxes = await detect(ort, det, c, meta.detector);
      seen.push({ i, names: boxes.map(b => b.name) });
      const p = boxes.filter(b => b.name === 'weight plate').sort((a, b) => b.w * b.h - a.w * a.h)[0];
      if (p) plates.push({ i, x: p.cx * c.width, y: p.cy * c.height, d: Math.max(p.w * c.width, p.h * c.height) });
    }
    if (i % 10 === 0) { say(`Analizando… ${Math.round((100 * i) / n)} %`); $('prog').value = i / n; }
  }
  pose.close();
  if (det) await det.release(); // libera la memoria de la GPU
  const dur = v.duration;
  v.removeAttribute('src'); v.load(); // suelta el decodificador: en Android el reproductor se quedaba sin vídeo

  const labels = [];
  for (let w = 0; w + WIN <= kp.length; w += WIN) {
    if (move) { labels.push(move); continue; }
    const names = new Set(seen.filter(q => q.i >= w && q.i < w + WIN).flatMap(q => q.names));
    const f = poseFeatures(kp.slice(w, w + WIN), meta.equipment.map(e => +names.has(e)));
    labels.push(f ? mlp(meta.movement, f) : 'other');
  }
  const blocks = analyze(kp, labels);
  say('');
  render({ url, kp, plates, blocks, w: c.width, h: c.height, dur, move: move || blocks[0]?.movimiento });
}

async function detect(ort, det, src, { resolution: R, classes }) {
  const d = detect.canvas ??= Object.assign(document.createElement('canvas'), { width: R, height: R });
  const g = d.getContext('2d', { willReadFrequently: true });
  g.drawImage(src, 0, 0, R, R);
  const px = g.getImageData(0, 0, R, R).data, x = new Float32Array(3 * R * R);
  const M = [0.485, 0.456, 0.406], S = [0.229, 0.224, 0.225]; // normalización ImageNet, como RF-DETR
  for (let i = 0; i < R * R; i++) for (let k = 0; k < 3; k++) x[k * R * R + i] = (px[4 * i + k] / 255 - M[k]) / S[k];
  const out = await det.run({ input: new ort.Tensor('float32', x, [1, 3, R, R]) });
  const box = out.dets.data, lg = out.labels.data, [, nq, nc] = out.labels.dims, res = [];
  for (let q = 0; q < nq; q++) { // DETR: una caja por query, sin NMS
    let k = 0;
    for (let j = 1; j < nc; j++) if (lg[q * nc + j] > lg[q * nc + k]) k = j;
    if (classes[k] && 1 / (1 + Math.exp(-lg[q * nc + k])) >= DET_THRESHOLD)
      res.push({ name: classes[k], cx: box[4 * q], cy: box[4 * q + 1], w: box[4 * q + 2], h: box[4 * q + 3] });
  }
  return res;
}

// Vista de análisis: vídeo con esqueleto y trayectoria, gráfica de velocidad sincronizada y tabla de reps.
function render({ url, kp, plates, blocks, w, h: H, dur, move }) {
  show('result');
  const v = $('player'), ov = $('overlay'), g = ov.getContext('2d');
  if (v.src) URL.revokeObjectURL(v.src);
  v.src = url;
  document.querySelector('[data-rate="1"]').click();
  // se dibuja en coordenadas del análisis (lado largo ≤ 640 px) pero a 1920: nítido en retina y en el vídeo exportado
  const K = 1920 / Math.max(w, H);
  ov.width = Math.round(w * K); ov.height = Math.round(H * K);
  const { pts, source, mpp } = track(kp, plates, move);
  const reps = blocks.flatMap(b => b.reps_detalle.map((r, k, a) => {
    // t pasa a ser el final de la subida: ahí acaba la rep en el vídeo, el panel y la tabla
    const { up, v: vUp } = ascent(pts, r, mpp), vs = up.map(p => p.v).filter(x => x != null);
    return { ...r, t: up.at(-1)?.t ?? r.t, move: b.movimiento, from: k ? a[k - 1].t : Math.max(b.desde_s, r.abajo - 1.5),
      secs: k ? r.t - a[k - 1].t : null, vUp, vMax: vs.length ? Math.max(...vs) : null };
  }));
  $('stage').classList.toggle('side', H > w); // vídeo vertical: panel al lado; apaisado: debajo

  $('title').textContent = [...new Set(blocks.map(b => b.movimiento))].join(' · ') || 'Sin ejercicio reconocido';
  $('source').textContent = `· punto seguido: ${source}${source === 'el disco' ? '' : ', aproximada'}`;
  const withChecks = reps.filter(r => Object.keys(r.checks).length);
  const clean = withChecks.filter(r => Object.values(r.checks).every(c => c.ok)).length;
  $('tiles').replaceChildren(...[
    [reps.length, blocks.length && blocks.every(b => b.reps == null) ? 'ciclos' : 'reps'],
    [num(avg(reps.map(r => r.secs).filter(x => x != null))), 's por rep'],
    [withChecks.length ? `${clean}/${withChecks.length}` : '–', 'con buena técnica'],
    [num(avg(reps.map(r => r.vUp).filter(x => x != null)), 2), 'm/s de subida media'],
  ].map(([val, label]) => h('div', { className: 'tile' }, h('b', {}, String(val)), h('span', {}, label))));
  $('report').replaceChildren(...report(blocks, reps.map(r => r.vUp)).flatMap(({ title, items }) => [h('h4', {}, title),
    h('ul', {}, ...items.map(([b, t]) => h('li', {}, ...(b ? [h('b', {}, b), ' '] : []), t)))]));

  const names = [...new Set(reps.flatMap(r => Object.keys(r.checks)))];
  const multi = new Set(reps.map(r => r.move)).size > 1, secs = reps.some(r => r.secs != null);
  const head = ['Rep', ...(multi ? ['Ejercicio'] : []), 'Momento', ...(secs ? ['s'] : []), 'm/s subida', ...names.map(c => CHECK_NAMES[c].split(' (')[0])];
  $('reps').replaceChildren(
    h('thead', {}, h('tr', {}, ...head.map(t => h('th', { scope: 'col' }, t)))),
    h('tbody', {}, ...reps.map((r, k) => {
      const tr = h('tr', { tabIndex: 0 }, h('td', {}, `R${k + 1}`), ...(multi ? [h('td', { className: 'txt' }, r.move)] : []),
        h('td', {}, clock(r.t)), ...(secs ? [h('td', {}, num(r.secs))] : []), h('td', {}, num(r.vUp, 2)),
        ...names.map(c => !r.checks[c] ? h('td', {}, '')
          : h('td', { className: r.checks[c].ok ? 'ok' : 'ko', ariaLabel: r.checks[c].ok ? 'bien' : 'falla' }, r.checks[c].ok ? '✓' : '✗')));
      tr.onclick = () => { v.currentTime = r.from; v.play(); };
      tr.onkeydown = e => { if (e.key === 'Enter') tr.onclick(); };
      return tr;
    })));
  $('repsWrap').hidden = !reps.length;

  const hip = f => both(f, ...JOINTS[1].slice(1)); // ángulo hombro-cadera-rodilla, el 2 del panel
  const setHead = chart(pts, kp.flatMap((f, i) => f ? [{ t: i / POSE_FPS, v: hip(f) }] : []), reps, dur, t => { v.currentTime = t; });
  const css = getComputedStyle(document.documentElement), accent = css.getPropertyValue('--accent').trim();
  const onAccent = css.getPropertyValue('--on-accent').trim(), setCoach = coach(reps);
  // Cada rep deja su trayectoria con un color de mapa de calor: primeras rojas, últimas amarillas.
  const heatRGB = k => {
    const x = reps.length > 1 ? (2 * k) / (reps.length - 1) : 0, i = Math.min(1, x | 0), f = x - i;
    return HEAT[i].map((c, j) => Math.round(c + (HEAT[i + 1][j] - c) * f));
  };
  const heat = k => `rgb(${heatRGB(k)})`;
  const setStrip = strip(reps, heatRGB, r => { v.currentTime = r.from; v.play(); });
  // de cada rep hecha queda solo la subida, que es lo que se mide; con la bajada encima salía el doble de rayas
  const drawn = smooth(pts), paths = reps.map(r => drawn.filter(p => p.t >= r.abajo && p.t <= r.t));
  const line = (ps, color, width) => {
    g.strokeStyle = color; g.lineWidth = width; g.beginPath();
    ps.forEach((p, k) => k ? g.lineTo(p.x, p.y) : g.moveTo(p.x, p.y));
    g.stroke();
  };
  // deslizador: quedan las trayectorias de las reps ya hechas hasta RX (por defecto todas); moverlo lleva el vídeo
  // al final de RX. La barra se colorea hasta el tirador con los colores de R1…RX, los mismos del vídeo; el resto, gris
  const hx = Object.assign($('heatX'), { max: reps.length, value: reps.length });
  const label = () => {
    const x = +hx.value, f = reps.length > 2 ? (x - 2) / (reps.length - 2) : 1;
    const stops = [0, 1, 2, 3, 4].map(i => heat(Math.round((i * (x - 1)) / 4)));
    hx.style.background = `linear-gradient(90deg, ${stops}) 0 / ${f * 100}% 100% no-repeat, var(--line)`;
    $('heatOut').textContent = `R1–R${x} de ${reps.length}`;
    hx.ariaValueText = `de R1 a R${x} de ${reps.length}`;
  };
  hx.oninput = () => { label(); v.pause(); v.currentTime = reps[hx.value - 1].t + 0.05; };
  label();
  $('heatKey').hidden = reps.length < 2;
  // tarjeta del HUD arriba a la izquierda: texto en el 36 % izquierdo, la curva de velocidad del vídeo entero en el resto
  const S = Math.min(w, H), pad = S * 0.04, cw = Math.min(w - 2 * pad, S * 0.92), ch = S * 0.24;
  const vTop = Math.max(0.1, ...drawn.map(p => Math.abs(p.v ?? 0)));
  const X = t => pad + cw * (0.36 + (0.6 * t) / dur), Y = vv => pad + ch / 2 - (vv / vTop) * ch * 0.4;
  const spark = new Path2D();
  drawn.reduce((pen, p) => p.v == null ? false : (spark[pen ? 'lineTo' : 'moveTo'](X(p.t), Y(p.v)), true), false);
  const rows = [...$('reps').tBodies[0].rows], id = render.id = (render.id ?? 0) + 1;
  let lastRow = -1, rec = null; // rec: lienzo del vídeo exportado mientras se graba
  const frame = () => {
    if (render.id !== id) return; // otro vídeo: este bucle se acaba
    requestAnimationFrame(frame);
    if ($('result').hidden) return;
    // la pose va a 10 fps y el vídeo a 30: se interpola entre los dos frames de pose más cercanos para que no salte
    const t = v.currentTime, i = t * POSE_FPS, a = kp[Math.floor(i)], b = kp[Math.ceil(i)];
    const f = a && b ? a.map((p, j) => [lerp(p[0], b[j][0], i % 1), lerp(p[1], b[j][1], i % 1)]) : a ?? b;
    g.setTransform(K, 0, 0, K, 0, 0); g.clearRect(0, 0, w, H);
    g.lineCap = g.lineJoin = 'round';
    if (f) { // esqueleto: hombros y caderas en blanco, lado izquierdo lila, derecho azul, articulaciones con punto
      g.lineWidth = w / 250;
      for (const [a, b] of SKELETON) {
        g.strokeStyle = SIDE[b - a === 1 ? 'c' : a % 2 ? 'l' : 'r'];
        g.beginPath(); g.moveTo(...f[a]); g.lineTo(...f[b]); g.stroke();
      }
      g.fillStyle = '#fff'; g.strokeStyle = 'rgba(0,0,0,.6)'; g.lineWidth = w / 600;
      for (const j of new Set(SKELETON.flat())) { g.beginPath(); g.arc(...f[j], w / 220, 0, 2 * Math.PI); g.fill(); g.stroke(); }
      // número de cada ángulo del panel, a la izquierda de su articulación: encima tapaba el punto que se sigue
      const r = Math.max(w, H) / 50;
      g.font = `700 ${Math.round(r * 1.2)}px system-ui, sans-serif`; g.textAlign = 'center'; g.textBaseline = 'middle';
      JOINTS.forEach(([, , j], n) => {
        const x = (f[j][0] + f[j + 1][0]) / 2 - 2.2 * r, y = (f[j][1] + f[j + 1][1]) / 2;
        g.beginPath(); g.arc(x, y, r, 0, 2 * Math.PI); g.fillStyle = accent; g.fill(); g.strokeStyle = '#000'; g.stroke();
        g.fillStyle = onAccent; g.fillText(n + 1, x, y + 1);
      });
    }
    const k = reps.findLastIndex(r => r.from <= t), inRep = k >= 0 && t <= reps[k].t;
    const done = reps.findLastIndex(r => r.t <= t) + 1, last = reps[done - 1];
    g.globalAlpha = 0.45; // las reps anteriores, atenuadas: la de ahora es la que se lee
    for (let j = 0; j < Math.min(+hx.value, done); j++) line(paths[j], heat(j), w / 300);
    g.globalAlpha = 1;
    // la rep en curso desde su inicio; fuera de una rep, los últimos 2 s en el color de la app
    const trail = drawn.filter(p => p.t <= t && (inRep ? p.t >= reps[k].from : p.t > t - 2)), col = inRep ? heat(k) : accent;
    const nx = drawn.find(p => p.t > t), pv = trail.at(-1); // el punto avanza entre frames, no a saltos
    if (pv && nx && nx.t - pv.t < 0.5) {
      const u = (t - pv.t) / (nx.t - pv.t); // la velocidad también: así el punto de la gráfica va sobre su línea
      trail.push({ ...pv, x: lerp(pv.x, nx.x, u), y: lerp(pv.y, nx.y, u), v: pv.v != null && nx.v != null ? lerp(pv.v, nx.v, u) : pv.v });
    }
    if (trail.length) {
      line(trail, col, w / 150);
      const p = trail.at(-1);
      g.beginPath(); g.arc(p.x, p.y, w / 80, 0, 2 * Math.PI);
      g.fillStyle = col; g.fill(); g.lineWidth = w / 300; g.strokeStyle = '#000'; g.stroke();
    }
    const vNow = trail.at(-1)?.v;
    // HUD: reps hechas, velocidad media de la última (sube de 0 a su valor en 0,3 s) y la curva con el cabezal
    g.fillStyle = 'rgba(0,0,0,.55)'; g.beginPath(); g.roundRect(pad, pad, cw, ch, ch / 8); g.fill();
    g.textAlign = 'left'; g.textBaseline = 'alphabetic';
    const tx = pad + ch * 0.15, font = (wt, k) => `${wt} ${Math.round(ch * k)}px system-ui, sans-serif`;
    if (reps.length) { g.fillStyle = '#fff'; g.font = font(500, 0.16); g.fillText(`${done}/${reps.length} reps`, tx, pad + ch * 0.28); }
    if (last?.vUp != null) {
      g.fillStyle = accent; g.font = font(700, 0.38);
      g.fillText(num(last.vUp * (v.paused ? 1 : Math.min(1, (t - last.t) / 0.3)), 2), tx, pad + ch * 0.7); // en pausa, la cifra entera
    }
    g.fillStyle = 'rgba(255,255,255,.7)'; g.font = font(400, 0.11); g.fillText('vel. media (m/s)', tx, pad + ch * 0.88);
    g.lineWidth = S / 300; g.strokeStyle = accent; g.stroke(spark);
    const px = X(t);
    g.lineWidth = S / 500; g.strokeStyle = '#fff'; g.beginPath(); g.moveTo(px, pad + ch * 0.08); g.lineTo(px, pad + ch * 0.92); g.stroke();
    if (vNow != null) { g.beginPath(); g.arc(px, Y(vNow), S / 120, 0, 2 * Math.PI); g.fillStyle = '#fff'; g.fill(); }
    setStrip(done);
    setHead(t, vNow, f && hip(f));
    setCoach(f, vNow, k, done);
    if (k !== lastRow) { rows[lastRow]?.classList.remove('now'); rows[k]?.classList.add('now'); lastRow = k; }
    if (rec) { rec.drawImage(v, 0, 0, ov.width, ov.height); rec.drawImage(ov, 0, 0); } // exportando: el frame con todo encima
  };
  frame();

  // Exportar: el vídeo con esqueleto, trayectoria y HUD grabados encima, en tiempo real (tarda lo que dura el vídeo).
  // ponytail: sin audio, Safari no tiene video.captureStream; se añadiría con WebAudio si se echa de menos
  const exp = $('export');
  const idle = () => Object.assign(exp, { disabled: false, textContent: 'Exportar vídeo', onclick: () => record().catch(e => {
    say(`No se pudo exportar: ${e.message}`); idle();
  }) });
  idle();
  exp.hidden = !(window.MediaRecorder && HTMLCanvasElement.prototype.captureStream);
  async function record() {
    const c = Object.assign(document.createElement('canvas'), { width: ov.width, height: ov.height }), muted = v.muted;
    const mimeType = ['video/mp4;codecs=avc1', 'video/mp4', 'video/webm'].find(t => MediaRecorder.isTypeSupported(t));
    const mr = new MediaRecorder(c.captureStream(30), { mimeType, videoBitsPerSecond: 8e6 }), chunks = [];
    mr.ondataavailable = e => chunks.push(e.data);
    Object.assign(exp, { disabled: true, textContent: 'Grabando…' });
    say('Exportando: deja la pantalla encendida hasta que acabe el vídeo.');
    document.querySelector('[data-rate="1"]').click();
    v.pause(); v.muted = true; // en silencio el móvil deja reproducir sin esperar otro toque
    if (v.currentTime) { v.currentTime = 0; await new Promise(r => v.addEventListener('seeked', r, { once: true })); }
    rec = c.getContext('2d'); mr.start();
    try {
      await v.play();
      await new Promise(r => v.addEventListener('ended', r, { once: true }));
    } finally { rec = null; v.muted = muted; await new Promise(r => { mr.onstop = r; mr.stop(); }); }
    const type = mr.mimeType.split(';')[0], file = new File(chunks, `wodvi.${type === 'video/mp4' ? 'mp4' : 'webm'}`, { type });
    say('');
    // compartir pide un toque reciente y grabar ha durado lo que el vídeo: por eso guardar es un segundo toque
    Object.assign(exp, { disabled: false, textContent: 'Guardar vídeo', onclick: () => navigator.canShare?.({ files: [file] })
      ? navigator.share({ files: [file] }).catch(() => {})
      : Object.assign(document.createElement('a'), { href: URL.createObjectURL(file), download: file.name }).click() });
  }
}

// Seguimiento por rep: cada rep entra como un círculo numerado según su velocidad de subida en cuanto termina
// en el vídeo, con el color de su trayectoria; la última lleva anillo y su cifra. Debajo, reps hechas, mejor y media.
function strip(reps, rgb, seek) {
  const svg = $('strip'), vals = reps.map(r => r.vUp).filter(x => x != null);
  $('trackWrap').hidden = !vals.length;
  if (!vals.length) return () => {};
  const W = svg.clientWidth || 600, R = 9, L = 18, Rt = 18;
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const step = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1].find(s => (hi - lo) / s <= 5) ?? 2;
  lo = Math.floor(lo / step) * step; hi = Math.max(lo + step, Math.ceil(hi / step) * step);
  const x = val => L + ((val - lo) / (hi - lo)) * (W - L - Rt);
  // cada círculo, en el nivel más bajo libre; se calcula de una vez para que no salten al ir entrando reps
  const placed = reps.map(() => null);
  reps.forEach((r, k) => {
    if (r.vUp == null) return;
    const X = x(r.vUp);
    let l = 0;
    while (placed.some(p => p && p.l === l && Math.abs(p.X - X) < 2 * R + 1)) l++;
    placed[k] = { X, l };
  });
  let shown = -1;
  return done => {
    if (done === shown) return;
    shown = done;
    svg.replaceChildren();
    const ok = reps.slice(0, done).flatMap((r, k) => placed[k] ? [k] : []);
    // crece con las pilas de las reps que ya han entrado: solo hacia abajo, el vídeo no se mueve
    const axisY = 22 + (Math.max(0, ...ok.map(k => placed[k].l)) + 1) * (2 * R + 2), H = axisY + 22;
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('height', H);
    svgEl('line', { x1: L, x2: W - Rt, y1: axisY, y2: axisY, class: 'axis' }, svg);
    for (let val = lo; val <= hi + 1e-9; val += step) {
      svgEl('line', { x1: x(val), x2: x(val), y1: axisY, y2: axisY + 4, class: 'axis' }, svg);
      svgEl('text', { x: x(val), y: axisY + 16, class: 'ax', 'text-anchor': 'middle' }, svg).textContent = num(val, step < 0.1 ? 2 : 1);
    }
    for (const k of ok) {
      const { X, l } = placed[k], c = rgb(k), d = svgEl('g', { class: 'dot', tabindex: 0 }, svg);
      svgEl('circle', { cx: X, cy: axisY - R - 2 - l * (2 * R + 2), r: R, fill: `rgb(${c})` }, d);
      svgEl('text', { x: X, y: axisY - R + 1 - l * (2 * R + 2), fill: ink(c), 'text-anchor': 'middle' }, d).textContent = k + 1;
      svgEl('title', {}, d).textContent = `R${k + 1} · ${num(reps[k].vUp, 2)} m/s · ${clock(reps[k].t)}`;
      d.onclick = () => seek(reps[k]);
      d.onkeydown = e => { if (e.key === 'Enter') seek(reps[k]); };
    }
    const k = ok.at(-1);
    if (k != null) {
      const { X, l } = placed[k];
      svgEl('circle', { cx: X, cy: axisY - R - 2 - l * (2 * R + 2), r: R + 3, class: 'ring' }, svg);
      svgEl('text', { x: Math.min(W - 40, Math.max(40, X)), y: 12, class: 'val', 'text-anchor': 'middle' }, svg)
        .textContent = `${num(reps[k].vUp, 2)} m/s`;
    }
    const v = ok.map(j => reps[j].vUp), best = ok.reduce((b, j) => (b == null || reps[j].vUp > reps[b].vUp ? j : b), null);
    $('live').replaceChildren(...[
      ['Reps', `${done} / ${reps.length}`],
      ['Mejor', best == null ? '–' : num(reps[best].vUp, 2), best == null ? '' : `R${best + 1}`],
      ['Media', v.length ? num(avg(v), 2) : '–', v.length ? 'm/s' : ''],
    ].map(([label, val, note]) => h('div', {}, h('span', {}, label), h('b', {}, val), note ? h('small', {}, note) : '')));
  };
}

// Panel junto al vídeo, como el de un entrenador: rep y velocidad ahora, ángulos numerados como en el esqueleto y la
// última rep hecha con sus tiempos y sus checks. Solo se toca el DOM cuando cambia lo que se ve.
function coach(reps) {
  $('cJoints').replaceChildren(...JOINTS.map(([name], n) => h('li', {}, h('i', {}, String(n + 1)), name, h('b', { id: `cJ${n}` }))));
  let shown = -1;
  return (f, v, k, done) => {
    set('cRep', reps.length ? `Rep ${k + 1 || '–'} de ${reps.length}` : 'Sin reps');
    set('cV', num(v, 2));
    set('cDir', v == null ? 'm/s' : v > 0.05 ? 'm/s · subiendo' : v < -0.05 ? 'm/s · bajando' : 'm/s · quieto');
    JOINTS.forEach(([, a, b, c], n) => set(`cJ${n}`, f ? `${Math.round(both(f, a, b, c))}°` : '–'));
    if (done === shown) return;
    shown = done;
    const r = reps[done - 1];
    $('cLast').hidden = !r;
    if (!r) return;
    set('cLastT', `Rep ${done} hecha`);
    $('cNums').replaceChildren(...[['Subida media', `${num(r.vUp, 2)} m/s`], ['Pico', `${num(r.vMax, 2)} m/s`],
      ['Bajada', `${num(r.abajo - r.from)} s`], ['Subida', `${num(r.t - r.abajo)} s`]]
      .flatMap(([a, b]) => [h('dt', {}, a), h('dd', {}, b)]));
    $('cChecks').replaceChildren(...Object.entries(r.checks).map(([c, { value, ok }]) => h('li', { className: ok ? 'ok' : 'ko' },
      h('span', { ariaLabel: ok ? 'bien' : 'falla' }, ok ? '✓' : '✗'), ' ', h('b', {}, CHECK_NAMES[c].split(' (')[0]),
      h('small', {}, checkText(c, value)), ok ? '' : h('small', { className: 'cue' }, TIPS[c].split(/[.:](?: |$)/)[0]))));
  };
}

const NS = 'http://www.w3.org/2000/svg';
const svgEl = (tag, attrs, parent) => {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  parent.append(e);
  return e;
};

// Dos gráficas con el mismo eje de tiempo: velocidad vertical arriba y ángulo de cadera debajo. Dos gráficas y no dos
// ejes en una porque con dos escalas el cruce de las líneas no significa nada. Marcas de rep arriba y cabezal con un
// punto en cada serie; la fila de encima hace de leyenda y da los valores del cabezal, o de donde apunta el ratón.
// Tocar o arrastrar mueve el vídeo.
function chart(pts, angs, reps, dur, seek) {
  const svg = $('chart');
  svg.replaceChildren();
  // T: marcas de rep encima; T–V: velocidad; A0–A1: ángulo, 180° arriba; debajo, el tiempo
  const W = svg.clientWidth || 600, L = 34, R = 10, T = 26, V = 178, A0 = 200, A1 = 276, H = A1 + 22;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('height', H);
  const top = Math.max(0.5, Math.ceil(Math.max(0, ...pts.map(p => Math.abs(p.v ?? 0))) * 2) / 2);
  const step = top <= 1 ? 0.5 : top <= 3 ? 1 : 2;
  const x = t => L + (t / dur) * (W - L - R), y = val => T + ((top - val) / (2 * top)) * (V - T);
  const ya = a => A0 + ((180 - a) / 180) * (A1 - A0);
  const grid = (Y, cls, label) => {
    svgEl('line', { x1: L, x2: W - R, y1: Y, y2: Y, class: cls }, svg);
    svgEl('text', { x: L - 6, y: Y + 3.5, class: 'ax', 'text-anchor': 'end' }, svg).textContent = label;
  };
  for (let val = -Math.floor(top / step) * step; val <= top + 1e-9; val += step) grid(y(val), val ? 'grid' : 'zero', num(val, step < 1 ? 1 : 0));
  for (const a of [0, 90, 180]) grid(ya(a), 'grid', `${a}°`);
  const xs = [5, 10, 15, 30, 60, 120].find(st => dur / st <= 6) ?? 300;
  for (let t = 0; t <= dur; t += xs)
    svgEl('text', { x: x(t), y: H - 6, class: 'ax', 'text-anchor': 'middle' }, svg).textContent = clock(t).replace(/,\d$/, '');
  // cada serie, cortada donde falta el dato o hay un hueco de 0,7 s o más
  const line = (ps, Y, cls) => {
    let d = '', prev = null;
    for (const p of ps) {
      if (p.v == null) { prev = null; continue; }
      d += `${prev && p.t - prev.t < 0.7 ? 'L' : 'M'}${x(p.t).toFixed(1)} ${Y(p.v).toFixed(1)}`;
      prev = p;
    }
    svgEl('path', { d, class: cls }, svg);
  };
  line(pts, y, 'series');
  line(angs, ya, 'series angle');
  const every = [1, 2, 5, 10, 20].find(n => ((W - L - R) / Math.max(1, reps.length)) * n >= 28) ?? 50;
  let lastX = -Infinity;
  reps.forEach((r, k) => {
    const X = x(r.t), cs = Object.values(r.checks);
    if (((k + 1) % every === 0 || every === 1) && X - lastX >= 26) { // reps muy juntas: solo la primera lleva nombre
      svgEl('text', { x: X, y: 9, class: 'rep', 'text-anchor': 'middle' }, svg).textContent = `R${k + 1}`;
      lastX = X;
    }
    // rep bien: raya verde; con fallo: aspa roja (forma y color, no solo color); sin comprobaciones: raya gris
    if (cs.some(c => !c.ok)) svgEl('path', { d: `M${X - 3} 15l6 6m0-6l-6 6`, class: 'ko' }, svg);
    else svgEl('line', { x1: X, x2: X, y1: 14, y2: 22, class: cs.length ? 'tick' : 'tick none' }, svg);
  });
  $('legNone').hidden = reps.every(r => Object.keys(r.checks).length);
  const head = svgEl('line', { y1: T - 2, y2: A1, class: 'head' }, svg);
  const hair = svgEl('line', { y1: T - 2, y2: A1, class: 'hair', visibility: 'hidden' }, svg);
  const dots = [[svgEl('circle', { r: 4, class: 'pt' }, svg), y], [svgEl('circle', { r: 4, class: 'pt angle' }, svg), ya]];
  const tAt = e => Math.min(dur, Math.max(0, ((e.clientX - svg.getBoundingClientRect().left - L) / (W - L - R)) * dur));
  let hover = null; // [t, velocidad, ángulo] donde apunta el ratón; null: los del cabezal
  svg.onpointermove = e => {
    const t = tAt(e), p = pts.reduce((b, q) => q.v != null && Math.abs(q.t - t) < Math.abs(b.t - t) ? q : b, { t: Infinity });
    if (e.buttons) seek(t);
    if (!Number.isFinite(p.t)) return;
    hair.setAttribute('x1', x(p.t)); hair.setAttribute('x2', x(p.t)); hair.setAttribute('visibility', 'visible');
    hover = [p.t, p.v, angs.find(q => Math.abs(q.t - p.t) < 0.05)?.v];
  };
  svg.onpointerleave = () => { hair.setAttribute('visibility', 'hidden'); hover = null; };
  svg.onpointerdown = e => seek(tAt(e));
  return (t, v, a) => {
    head.setAttribute('x1', x(t)); head.setAttribute('x2', x(t));
    const [at, ...vals] = hover ?? [t, v, a];
    vals.forEach((val, k) => {
      const [dot, Y] = dots[k];
      dot.setAttribute('visibility', val == null ? 'hidden' : 'visible');
      if (val != null) { dot.setAttribute('cx', x(at)); dot.setAttribute('cy', Y(val)); }
    });
    set('rV', num(vals[0], 2)); set('rA', vals[1] == null ? '–' : `${Math.round(vals[1])}°`); set('rT', clock(at));
  };
}

$('move').append(...Object.keys(MOVES).map(m => new Option(m)));
for (const el of document.querySelectorAll('input[type=file]'))
  el.onchange = () => el.files[0] && run(el.files[0]).catch(e => { show('home'); say(`Error: ${e.message}`); })
    .finally(() => { el.value = ''; });
for (const b of document.querySelectorAll('[data-step]'))
  b.onclick = () => { const v = $('player'); v.pause(); v.currentTime = Math.max(0, v.currentTime + Number(b.dataset.step)); };
for (const b of document.querySelectorAll('[data-rate]'))
  b.onclick = () => {
    $('player').playbackRate = Number(b.dataset.rate);
    for (const o of document.querySelectorAll('[data-rate]')) o.setAttribute('aria-pressed', o === b);
  };
$('again').onclick = () => { $('player').pause(); say(''); show('home'); };
if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js');
