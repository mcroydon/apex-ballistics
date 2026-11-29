interface WasmExports {
  memory: WebAssembly.Memory;
  wasm_alloc(len: number): number;
  wasm_free(ptr: number, len: number): void;
  wasm_dispatch(ptr: number, len: number): number;
  wasm_result_ptr(): number;
  wasm_result_len(): number;
}

let instancePromise: Promise<WasmExports> | null = null;
const encoder = new TextEncoder();
const decoder = new TextDecoder();

async function loadWasm(wasmUrl: string): Promise<WasmExports> {
  if (!instancePromise) {
    instancePromise = (async () => {
      const resp = await fetch(wasmUrl);
      if (!resp.ok) {
        throw new Error(`Failed to fetch WASM (${resp.status}): ${wasmUrl}`);
      }
      const bytes = await resp.arrayBuffer();
      const { instance } = await WebAssembly.instantiate(bytes, {});
      return instance.exports as unknown as WasmExports;
    })();
  }
  return instancePromise;
}

function serializeKv(payload: Record<string, string | number | boolean>): string {
  const lines: string[] = [];
  for (const [k, v] of Object.entries(payload)) {
    if (typeof v === 'boolean') {
      lines.push(`${k}=${v ? '1' : '0'}`);
    } else {
      lines.push(`${k}=${v}`);
    }
  }
  return lines.join('\n');
}

export async function callWasm<T>(
  payload: Record<string, string | number | boolean>,
  wasmUrl = '/apex_ballistics_wasm.wasm'
): Promise<T> {
  const wasm = await loadWasm(wasmUrl);
  const text = serializeKv(payload);
  const bytes = encoder.encode(text);
  const ptr = wasm.wasm_alloc(bytes.length);
  const t0 = performance.now();
  try {
    new Uint8Array(wasm.memory.buffer, ptr, bytes.length).set(bytes);
    wasm.wasm_dispatch(ptr, bytes.length);
    const resPtr = wasm.wasm_result_ptr();
    const resLen = wasm.wasm_result_len();
    const resBytes = new Uint8Array(wasm.memory.buffer, resPtr, resLen);
    const json = decoder.decode(resBytes);
    const parsed = JSON.parse(json) as T & { error?: string; elapsedMs?: number };
    if (parsed && typeof parsed === 'object' && 'error' in parsed && parsed.error) {
      throw new Error(parsed.error);
    }
    if (parsed && typeof parsed === 'object') {
      parsed.elapsedMs = Math.round((performance.now() - t0) * 100) / 100;
    }
    return parsed;
  } finally {
    wasm.wasm_free(ptr, bytes.length);
  }
}
