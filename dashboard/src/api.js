// Thin JSON client for the Tunely REST API (proxied to :8851 in dev).

async function request(method, path, body) {
  const res = await fetch(path, {
    method,
    headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  let data = null;
  const text = await res.text();
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = text;
    }
  }
  if (!res.ok) {
    let detail = data && data.detail !== undefined ? data.detail : data;
    if (Array.isArray(detail)) detail = detail.map((d) => d.msg || JSON.stringify(d)).join("; ");
    const err = new Error(typeof detail === "string" && detail ? detail : `${res.status} ${res.statusText}`);
    err.status = res.status;
    throw err;
  }
  return data;
}

export const api = {
  experiments: () => request("GET", "/api/experiments"),
  experiment: (id) => request("GET", `/api/experiments/${id}`),
  history: (id) => request("GET", `/api/experiments/${id}/history`),
  audit: (id) => request("GET", `/api/experiments/${id}/audit`),
  sharedWork: (id) => request("GET", `/api/experiments/${id}/shared-work`),
  rank: (id, body) => request("POST", `/api/experiments/${id}/rank`, body),
  postOp: (id, body) => request("POST", `/api/experiments/${id}/ops`, body),
  op: (opId) => request("GET", `/api/ops/${opId}`),
};

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** Post an IC Ops command and wait until the engine applies or rejects it. */
export async function runOp(expId, body, { timeoutMs = 120000 } = {}) {
  const { op_id } = await api.postOp(expId, body);
  const t0 = Date.now();
  let delay = 300;
  while (Date.now() - t0 < timeoutMs) {
    await sleep(delay);
    delay = Math.min(1500, delay * 1.5);
    const op = await api.op(op_id);
    if (op.status !== "pending") return op;
  }
  return { id: op_id, status: "pending", message: "still pending — the engine applies ops between tasks" };
}
