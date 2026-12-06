const API_BASE = import.meta.env.VITE_API_BASE || 'http://127.0.0.1:8000';

async function handleResponse(res) {
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(errText || `Request failed with status ${res.status}`);
  }
  return res.json();
}

export const api = {
  getHealth: () => fetch(`${API_BASE}/api/health`).then(handleResponse),
  getDatasets: () => fetch(`${API_BASE}/api/datasets`).then(handleResponse),
  getMetrics: () => fetch(`${API_BASE}/api/metrics`).then(handleResponse),

  analyzeSpeech: (file, demoType = null) => {
    if (demoType) {
      return fetch(`${API_BASE}/api/speech/analyze?demo_type=${demoType}`, { method: 'POST' }).then(handleResponse);
    }
    const fd = new FormData();
    fd.append('file', file);
    return fetch(`${API_BASE}/api/speech/analyze`, { method: 'POST', body: fd }).then(handleResponse);
  },

  analyzeHandwriting: (file, demoType = null) => {
    if (demoType) {
      return fetch(`${API_BASE}/api/handwriting/analyze?demo_type=${demoType}`, { method: 'POST' }).then(handleResponse);
    }
    const fd = new FormData();
    fd.append('file', file);
    return fetch(`${API_BASE}/api/handwriting/analyze`, { method: 'POST', body: fd }).then(handleResponse);
  },

  analyzeBiomarkers: (file, demo = false, rowIndex = 0) => {
    if (demo) {
      return fetch(`${API_BASE}/api/biomarkers/analyze?demo=true&row_index=${rowIndex}`, { method: 'POST' }).then(handleResponse);
    }
    const fd = new FormData();
    fd.append('file', file);
    return fetch(`${API_BASE}/api/biomarkers/analyze?row_index=${rowIndex}`, { method: 'POST', body: fd }).then(handleResponse);
  },

  predictMultimodal: (payload) =>
    fetch(`${API_BASE}/api/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }).then(handleResponse),
};
