// model_cache.js -- download big model files once and keep them in the Cache API (pages and workers, secure contexts only).
//
// Versioned files (the normal case): the caller passes { version } that changes whenever the file's content changes (a content
// hash from a manifest, or a pinned repository commit). The entry is stored under url + "?cache-v=<version>" and reused with NO
// network request at all -- no revalidation that can fail, works offline. The stored size is checked so a truncated entry is
// thrown away. Older versions of the same file are deleted when a new one is stored.
// Unversioned files fall back to a cheap HEAD + ETag comparison.
//
// The page should also call requestPersistentStorage() once: without it the browser may evict the cache under storage pressure.
const CACHE_NAME = "pixel-scene-models-v1";
const HEAD_TIMEOUT_MS = 4000;
export const cacheStats = { hits: 0, misses: 0, netBytes: 0, errors: [] };

const versionOf = (h) => h.get("etag") || [h.get("last-modified"), h.get("content-length")].filter(Boolean).join("|") || "";
const keyFor = (url, version) => `${url}${url.includes("?") ? "&" : "?"}cache-v=${encodeURIComponent(version)}`;

async function openCache() {
  try { return typeof caches !== "undefined" ? await caches.open(CACHE_NAME) : null; } catch (e) { cacheStats.errors.push(`open: ${e.message}`); return null; }
}

async function readBody(res, onBytes) {
  const total = Number(res.headers.get("content-length")) || 0;
  if (!res.body) { const b = new Uint8Array(await res.arrayBuffer()); if (onBytes) onBytes(b.length, b.length); return b; }
  const reader = res.body.getReader(), parts = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); loaded += value.length; if (onBytes) onBytes(loaded, total);
  }
  const out = new Uint8Array(loaded);
  let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

async function remoteVersion(url) {
  const ctl = typeof AbortController !== "undefined" ? new AbortController() : null;
  const t = ctl ? setTimeout(() => ctl.abort(), HEAD_TIMEOUT_MS) : 0;
  try {
    const r = await fetch(url, { method: "HEAD", cache: "no-store", signal: ctl ? ctl.signal : undefined });
    return r.ok ? versionOf(r.headers) : null;   // null = could not check -> trust the stored copy
  } catch { return null; } finally { if (t) clearTimeout(t); }
}

/** Fetch url as bytes, from the Cache API when possible.
 *  @param {string} url
 *  @param {(loaded:number,total:number)=>void} [onBytes] progress (also reported for cache hits)
 *  @param {{version?:string, bytes?:number}} [o] version: content hash / pinned commit; bytes: expected size (checked on hit and miss)
 *  @returns {Promise<Uint8Array>} */
export async function fetchBytesCached(url, onBytes = null, o = {}) {
  const version = o.version ? String(o.version) : "";
  const expect = Number(o.bytes) || 0;
  const cache = await openCache();
  const key = version ? keyFor(url, version) : url;
  if (cache) {
    try {
      const hit = await cache.match(key);
      if (hit) {
        let ok = true;
        if (!version) {
          const stored = hit.headers.get("x-model-version") || "";
          const now = await remoteVersion(url);
          ok = now === null || !stored || now === stored;
        }
        if (ok) {
          const bytes = await readBody(hit, onBytes);
          const want = expect || Number(hit.headers.get("x-model-bytes")) || 0;
          if (!want || bytes.length === want) { cacheStats.hits++; return bytes; }
          cacheStats.errors.push(`truncated ${url.split("/").pop()}: ${bytes.length}/${want}`);
        }
        await cache.delete(key);
      }
    } catch (e) { cacheStats.errors.push(`read: ${e.message}`); }
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to download ${url} (${res.status})`);
  const bytes = await readBody(res, onBytes);
  cacheStats.misses++; cacheStats.netBytes += bytes.length;
  if (expect && bytes.length !== expect) throw new Error(`Download of ${url} is ${bytes.length} bytes, expected ${expect}`);
  if (cache) {
    try {
      const headers = { "content-type": "application/octet-stream", "content-length": String(bytes.length), "x-model-bytes": String(bytes.length), "x-model-version": version || versionOf(res.headers) };
      await cache.put(key, new Response(bytes, { headers }));   // awaited: the entry is complete before the model is reported ready
      if (version) for (const req of await cache.keys()) if (req.url !== key && (req.url === url || req.url.startsWith(`${url}${url.includes("?") ? "&" : "?"}cache-v=`))) await cache.delete(req);
    } catch (e) { cacheStats.errors.push(`write ${url.split("/").pop()}: ${e.name || ""} ${e.message}`); }   // quota etc.: just not cached
  }
  return bytes;
}

/** Ask the browser not to evict this site's storage (Chromium decides silently from site engagement; Safari 17+ may grant;
 *  Firefox would show a permission prompt, so it is skipped there). Returns { persisted, usageMB, quotaMB }. */
export async function requestPersistentStorage() {
  const s = typeof navigator !== "undefined" && navigator.storage;
  if (!s) return { persisted: false, usageMB: 0, quotaMB: 0 };
  let persisted = false;
  try {
    persisted = s.persisted ? await s.persisted() : false;
    if (!persisted && s.persist && !/firefox/i.test(navigator.userAgent)) persisted = await s.persist();
  } catch { /* not supported */ }
  let usageMB = 0, quotaMB = 0;
  try { const e = await s.estimate(); usageMB = Math.round((e.usage || 0) / 1e6); quotaMB = Math.round((e.quota || 0) / 1e6); } catch { /* ignore */ }
  return { persisted, usageMB, quotaMB };
}
