// Session history: summaries only, newest first, max 20, in localStorage (memory fallback if blocked).
import { HISTORY_MAX } from './config.js';

const KEY = 'trifusion.history.v1';
let memory = [];

export function list() {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) || '[]');
    if (Array.isArray(v)) memory = v.filter((s) => s && typeof s.id === 'string' && typeof s.headline === 'string' && Array.isArray(s.timeline)).slice(0, HISTORY_MAX);
  } catch { /* keep the in-memory copy */ }
  return memory;
}
export function save(summary) {
  memory = [summary, ...list().filter((s) => s.id !== summary.id)].slice(0, HISTORY_MAX);
  try { localStorage.setItem(KEY, JSON.stringify(memory)); } catch { /* private mode: memory only */ }
}
export const get = (id) => list().find((s) => s.id === id) || null;
export function clear() {
  memory = [];
  try { localStorage.removeItem(KEY); } catch { /* nothing to clear */ }
}
