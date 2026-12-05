const API = "/api";

async function call(method, path, body, isForm = false) {
  const opts = { method };
  if (body !== undefined) {
    if (isForm) opts.body = body;
    else {
      opts.headers = { "Content-Type": "application/json" };
      opts.body = JSON.stringify(body);
    }
  }
  const r = await fetch(`${API}${path}`, opts);
  if (!r.ok) {
    let msg = r.statusText;
    try {
      const j = await r.json();
      msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail || j);
    } catch {
      /* not json */
    }
    throw new Error(msg);
  }
  return r.json();
}

const enc = encodeURIComponent;

export const api = {
  template: () => call("GET", "/template"),
  projects: () => call("GET", "/projects"),
  createProject: (form) => call("POST", "/projects", form, true),
  project: (pid) => call("GET", `/projects/${pid}`),
  deleteProject: (pid) => call("DELETE", `/projects/${pid}`),
  health: (pid) => call("GET", `/projects/${pid}/health`),
  getConfig: (pid) => call("GET", `/projects/${pid}/config`),
  putConfig: (pid, yaml) => call("PUT", `/projects/${pid}/config`, { yaml }),
  putLabels: (pid, labels) => call("PUT", `/projects/${pid}/labels`, labels),
  images: (pid, refresh = false) => call("GET", `/projects/${pid}/images${refresh ? "?refresh=true" : ""}`),
  image: (pid, key) => call("GET", `/projects/${pid}/images/${enc(key)}`),
  imageUrl: (pid, key) => `${API}/projects/${pid}/images/${enc(key)}/file`,
  trace: (pid, key) => call("GET", `/projects/${pid}/images/${enc(key)}/trace`),
  save: (pid, key, annotations, approve = false) =>
    call("PUT", `/projects/${pid}/images/${enc(key)}/annotations`, { annotations, approve }),
  unverify: (pid, key) => call("POST", `/projects/${pid}/images/${enc(key)}/unverify`),
  sam2: (pid, key, box) => call("POST", `/projects/${pid}/images/${enc(key)}/sam2`, { box }),
  sam3: (pid, key, phrases, score_threshold, tiles) =>
    call("POST", `/projects/${pid}/images/${enc(key)}/sam3`, { phrases, score_threshold, tiles }),
  startJob: (pid, body) => call("POST", `/projects/${pid}/jobs`, body),
  job: (pid) => call("GET", `/projects/${pid}/jobs/current`),
  stopJob: (pid) => call("POST", `/projects/${pid}/jobs/current/stop`),
  exportUrl: (pid, format, excludeReview, images) =>
    `${API}/projects/${pid}/export?format=${format}&exclude_review=${excludeReview}&images=${images}`,
};
