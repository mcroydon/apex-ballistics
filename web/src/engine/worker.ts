/// <reference lib="webworker" />
import { callWasm } from './wasmClient';

interface WorkerRequest {
  id: number;
  payload: Record<string, string | number | boolean>;
}

self.onmessage = async (ev: MessageEvent<WorkerRequest>) => {
  const { id, payload } = ev.data;
  try {
    const data = await callWasm(payload, '/apex_ballistics_wasm.wasm');
    self.postMessage({ id, ok: true, data });
  } catch (err) {
    self.postMessage({
      id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
