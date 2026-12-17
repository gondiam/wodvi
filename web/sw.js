// Offline en el box: librerías y modelos desde caché; la app, de la red si hay y si no de caché.
const CACHE = 'wodvi';
const PINNED = ['cdn.jsdelivr.net', 'storage.googleapis.com']; // URLs con versión fija

const put = (req, res) => {
  if (res.ok) { const copy = res.clone(); caches.open(CACHE).then(c => c.put(req, copy)); }
  return res;
};
const cacheFirst = req => caches.match(req).then(hit => hit || fetch(req).then(r => put(req, r)));
// no-cache: pregunta siempre al servidor (304 si no cambió); sin él, el navegador puede dar una app.js vieja de su caché
const networkFirst = req => fetch(req, { cache: 'no-cache' }).then(r => put(req, r)).catch(() => caches.match(req));

// La página se guarda ya al instalar: antes solo entraba en caché al cargarla por segunda vez, y sin cobertura no abría.
self.addEventListener('install', e => {
  self.skipWaiting();
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(['./', 'app.js', 'analysis.js'])));
});
self.addEventListener('activate', e => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET') return;
  if (PINNED.includes(u.host) || u.pathname.endsWith('.onnx')) e.respondWith(cacheFirst(e.request)); // .onnx lleva ?v=
  else if (u.origin === location.origin) e.respondWith(networkFirst(e.request));
});
