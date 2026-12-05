import { POSE_FPS, WIN, analyze, mlp, poseFeatures, reportTemplate } from './analysis.js';

const CDN = 'https://cdn.jsdelivr.net/npm/';
const VISION = CDN + '@mediapipe/tasks-vision@1.3.0';
const ORT = CDN + 'onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs';
const WEBLLM = CDN + '@mlc-ai/web-llm@0.2.89/+esm';
const POSE_URL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task';
const LLM_MODEL = 'gemma3-1b-it-q4f16_1-MLC'; // ~0,7 GB; necesita WebGPU con shader-f16
const DET_THRESHOLD = 0.5;
const PROMPT = `Eres un entrenador de CrossFit. Abajo tienes en JSON el análisis automático de una grabación hecha con el móvil: \
bloques de ejercicio, repeticiones, segundos por rep, comprobaciones técnicas (cuántas reps salen bien y cuáles fallan), \
fatiga (primer tercio de reps frente al último) y, en halterofilia, cuánto se desplaza la barra en horizontal. \
Escribe en español un reporte breve para el atleta con cuatro apartados: Resumen, Lo que salió bien, Fallos técnicos y Recomendaciones. \
Usa solo los datos del JSON y no inventes cifras ni ejercicios. Si un dato es null o falta, di que no se pudo medir; \
suele ser por el ángulo de cámara, lo ideal es grabar de lado y con el cuerpo entero.`;

const $ = id => document.getElementById(id);
const say = t => { $('status').textContent = t; };

async function run(file) {
  $('table').textContent = $('report').textContent = '';
  say('Cargando modelos…');
  const meta = await (await fetch('models/meta.json')).json();
  const { FilesetResolver, PoseLandmarker } = await import(VISION + '/vision_bundle.mjs');
  const ort = await import(ORT);
  const pose = await PoseLandmarker.createFromOptions(await FilesetResolver.forVisionTasks(VISION + '/wasm'), {
    baseOptions: { modelAssetPath: POSE_URL, delegate: 'GPU' }, runningMode: 'VIDEO', numPoses: 1,
  });
  // ?v= cambia con cada entrenamiento, así el service worker no sirve un detector viejo
  const det = await ort.InferenceSession.create(`models/detector.onnx?v=${meta.version}`,
    { executionProviders: ['webgpu', 'wasm'] });

  const v = Object.assign(document.createElement('video'), { muted: true, playsInline: true, preload: 'auto' });
  v.src = URL.createObjectURL(file);
  await new Promise((ok, ko) => { v.onloadeddata = ok; v.onerror = () => ko(new Error('no puedo leer el vídeo')); });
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
    if (i % 2 === 0) { // detector a 5 fps; ponytail: trayectoria de barra gruesa, subir fps en bloques de barra si hace falta
      const boxes = await detect(ort, det, c, meta.detector);
      seen.push({ i, names: boxes.map(b => b.name) });
      const p = boxes.filter(b => b.name === 'weight plate').sort((a, b) => b.w * b.h - a.w * a.h)[0];
      if (p) plates.push({ i, x: p.cx * c.width, d: Math.max(p.w * c.width, p.h * c.height) });
    }
    if (i % 10 === 0) say(`Analizando… ${Math.round((100 * i) / n)} %`);
  }
  URL.revokeObjectURL(v.src);
  pose.close();
  await det.release(); // libera memoria antes de cargar el LLM

  const labels = [];
  for (let w = 0; w + WIN <= kp.length; w += WIN) {
    const names = new Set(seen.filter(q => q.i >= w && q.i < w + WIN).flatMap(q => q.names));
    const f = poseFeatures(kp.slice(w, w + WIN), meta.equipment.map(e => +names.has(e)));
    labels.push(f ? mlp(meta.movement, f) : 'other');
  }
  const blocks = analyze(kp, labels, plates);
  $('table').textContent = reportTemplate(blocks);
  if (blocks.length) await narrate(blocks);
  else say('');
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
      res.push({ name: classes[k], cx: box[4 * q], w: box[4 * q + 2], h: box[4 * q + 3] });
  }
  return res;
}

async function narrate(blocks) {
  const gpu = await navigator.gpu?.requestAdapter();
  if (!gpu?.features.has('shader-f16')) return say('Este móvil no puede ejecutar la IA del reporte; arriba tienes el análisis.');
  const webllm = await import(WEBLLM);
  if (!(await webllm.hasModelInCache(LLM_MODEL)) &&
      !confirm('Para redactar el reporte hay que descargar la IA una sola vez (~0,7 GB). Mejor con wifi. ¿Descargar ahora?'))
    return say('');
  const llm = await webllm.CreateMLCEngine(LLM_MODEL, { initProgressCallback: p => say(p.text) });
  say('Escribiendo el reporte…');
  const stream = await llm.chat.completions.create({
    stream: true, temperature: 0.3,
    messages: [{ role: 'user', content: `${PROMPT}\n\n${JSON.stringify(blocks)}` }],
  });
  for await (const ch of stream) $('report').textContent += (ch.choices[0]?.delta?.content ?? '').replace(/[*#]/g, '');
  await llm.unload();
  say('');
}

for (const el of document.querySelectorAll('input[type=file]'))
  el.onchange = () => el.files[0] && run(el.files[0]).catch(e => say(`Error: ${e.message}`)).finally(() => { el.value = ''; });
if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js');
