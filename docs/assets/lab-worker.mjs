import { bands } from './lab-bands.mjs';
import { Engine, rates, credit, creditRisk, reweight, stats } from './lab-engine.mjs';

const engine = new Engine();
let latest, baseline, current;
const pause = () => new Promise((resolve) => setTimeout(resolve, 0));

function calculate(s, o, previous) {
  const key = JSON.stringify([s, { ...o, buckets: false }]);
  if (previous?.key === key) return previous;
  const marketKey = JSON.stringify([s.trades, s.vol, s.zeros, { ...o, buckets: false }]);
  const reuse = previous?.marketKey === marketKey;
  const result = reuse ? reweight(s, o, previous.result) : engine.evaluate(s, o);
  if (!reuse) Object.assign(result.metrics, engine.rateRisk(s, o, result));
  Object.assign(result.metrics, creditRisk(s, o, result));
  return { key, marketKey, result };
}

async function buckets(s, o, entry, id) {
  if (entry.result.buckets) return;
  engine.prepare(s, o);
  const rows = [];
  for (const [i, t] of rates.entries()) {
    await pause();
    if (latest !== id) return;
    const risk =
      rates[i - 1] >= entry.result.end / 4
        ? { pv01: 0, ir01: 0 }
        : engine.rateRisk(s, o, entry.result, i);
    rows.push({ ...risk, t });
  }
  const spreads = credit.map((t, i) => ({ t, ...creditRisk(s, o, entry.result, i) }));
  entry.result.buckets = { rows, spreads };
}

function display(result) {
  if (!result) return;
  const { profiles, metrics, end, notional, buckets, losses } = result;
  return { profiles, metrics, end, notional, buckets, paths: losses.length };
}

let pending,
  busy = false;
self.onmessage = async ({ data }) => {
  pending = data;
  latest = data.id;
  if (busy) return;
  busy = true;
  while (pending) {
    const { id, live, base, preview, band, percent, options: o } = pending;
    pending = null;
    try {
      current = calculate(live, o, current);
      baseline = base ? calculate(base, o, baseline) : null;
      const a = current.result,
        b = baseline?.result;
      const paired = b ? stats(a.losses.map((x, i) => x - b.losses[i])).se : null;
      const ranges = band ? bands(a, b, band, percent, o.confidence) : null;
      const send = () =>
        self.postMessage({
          id,
          preview,
          live: display(a),
          base: display(b),
          paired,
          ranges,
          band,
          percent,
        });
      send();
      if (o.buckets) {
        await buckets(live, o, current, id);
        if (base && latest === id) await buckets(base, o, baseline, id);
        if (latest === id) send();
      }
    } catch (e) {
      self.postMessage({ id, error: e.message });
    }
    await pause();
  }
  busy = false;
};
