import { callWasm } from './wasmClient';

type Pending = {
  resolve: (data: unknown) => void;
  reject: (err: Error) => void;
};

class BallisticEngineBridge {
  private worker: Worker | null = null;
  private nextId = 1;
  private pending = new Map<number, Pending>();

  private ensureWorker(): Worker | null {
    if (typeof Worker === 'undefined') return null;
    if (!this.worker) {
      try {
        this.worker = new Worker(new URL('./worker.ts', import.meta.url), {
          type: 'module',
        });
        this.worker.onmessage = (ev: MessageEvent<{ id: number; ok: boolean; data?: unknown; error?: string }>) => {
          const { id, ok, data, error } = ev.data;
          const p = this.pending.get(id);
          if (!p) return;
          this.pending.delete(id);
          if (ok) p.resolve(data);
          else p.reject(new Error(error ?? 'WASM worker error'));
        };
        this.worker.onerror = () => {
          // Gracefully degrade to main-thread WASM if worker fails
          this.worker = null;
        };
      } catch {
        this.worker = null;
      }
    }
    return this.worker;
  }

  public async exec<T>(payload: Record<string, string | number | boolean>): Promise<T> {
    const w = this.ensureWorker();
    if (!w) {
      return callWasm<T>(payload);
    }
    return new Promise<T>((resolve, reject) => {
      const id = this.nextId++;
      this.pending.set(id, {
        resolve: resolve as (data: unknown) => void,
        reject,
      });
      w.postMessage({ id, payload });
    });
  }
}

export const engine = new BallisticEngineBridge();
