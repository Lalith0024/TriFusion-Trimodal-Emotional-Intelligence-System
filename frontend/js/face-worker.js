// Module worker: keeps emotion inference off the main thread so the preview stays smooth.
import { init, infer } from './face-core.js';

self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'init') { await init(data.config); self.postMessage({ type: 'ready' }); return; }
    const result = await infer(data.bitmap, null);
    data.bitmap.close();
    self.postMessage({ type: 'result', id: data.id, result });
  } catch (err) {
    self.postMessage({ type: 'error', id: data.id, message: String(err && err.message || err) });
  }
};
