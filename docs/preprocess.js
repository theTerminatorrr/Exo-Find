// Same steps as src/preprocessing.py. Settings come from model_config.json.
const median = a => {
  const s = Float64Array.from(a).sort(), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

export function preprocess(x, { window, upper_sigma, mad_floor }) {
  const n = x.length, half = (window - 1) / 2;
  const d = x.map((v, i) => {
    const win = [];
    for (let j = i - half; j <= i + half; j++) win.push(x[j < 0 ? -j - 1 : j >= n ? 2 * n - 1 - j : j]);
    return v - median(win);
  });
  const med = median(d);
  const mad = 1.4826 * median(d.map(v => Math.abs(v - med)));
  const mean = d.reduce((a, v) => a + v, 0) / n;
  const std = Math.sqrt(d.reduce((a, v) => a + (v - mean) ** 2, 0) / n);
  const sigma = Math.max(mad, mad_floor * std) + 1e-8;
  return d.map(v => (Math.min(v, med + upper_sigma * sigma) - med) / sigma);
}
