// Pointwise Monte Carlo uncertainty. Operate on the whole portfolio's
// pathwise values, preserving dependence across trades, dates and scenarios.
const array = (n) => new Float64Array(n);

function sample(result, key, n, percent) {
  const scale = percent ? 100 / (result.notional || 1) : 1;
  const paths = result.samples;
  const running = array(n),
    row = array(n);
  return (j) => {
    for (let p = 0; p < n; p++) {
      const i = j * n + p;
      if (key === 'contributions')
        row[p] = j < result.end ? result.creditInputs.discounted[i] * result.w[j] : 0;
      else if (key === 'running') {
        const current = paths.ee[i] ?? 0;
        if (j > 0) running[p] += ((paths.ee[i - n] ?? 0) + current) / 2;
        row[p] = j ? running[p] / j : current;
      } else row[p] = paths[key === 'pfe' ? 'ee' : key][i] ?? 0;
      row[p] *= scale;
    }
    return row;
  };
}

function meanInterval(row, positive = true) {
  let mean = row[0],
    ss = 0;
  for (let p = 1; p < row.length; p++) {
    const d = row[p] - mean;
    mean += d / (p + 1);
    ss += d * (row[p] - mean);
  }
  const radius = 1.96 * Math.sqrt(ss / (row.length * (row.length - 1)));
  return [positive ? Math.max(0, mean - radius) : mean - radius, mean + radius];
}

// PFE is a quantile. Use a paired nonparametric path bootstrap rather
// than applying the standard error of a mean to a tail statistic.
// Reuse the same path multiplicities across all dates and both books.
const reps = 199;
function resamples(n) {
  let seed = 0x3c57169d;
  return Array.from({ length: reps }, () => {
    const counts = new Uint16Array(n);
    for (let p = 0; p < n; p++) {
      seed ^= seed << 13;
      seed ^= seed >>> 17;
      seed ^= seed << 5;
      counts[Math.floor(((seed >>> 0) * n) / 4294967296)]++;
    }
    return counts;
  });
}

function tailQuantiles(row, weights, q) {
  const n = row.length,
    h = (n - 1) * q,
    rank = Math.floor(h),
    fraction = h - rank;
  const index = Uint32Array.from({ length: n }, (_, i) => i).sort((a, b) => row[a] - row[b]);
  return weights.map((counts) => {
    let left = n,
      upper;
    for (let i = n - 1; i >= 0; i--) {
      left -= counts[index[i]];
      if (left > rank + 1) continue;
      const v = row[index[i]];
      if (left <= rank) return v + fraction * ((upper ?? v) - v);
      if (counts[index[i]]) upper = v;
    }
    return 0;
  });
}

function percentile(xs) {
  xs.sort((a, b) => a - b);
  return [xs[4], xs[194]];
}

export function bands(live, base, key, percent, confidence) {
  const n = live.losses.length;
  const a = sample(live, key, n, percent),
    b = base && sample(base, key, n, percent);
  const result = { live: [], base: [], diff: [], gross: [] };
  const count = Math.max(1, live.end, base?.end ?? 0) + (key === 'contributions' ? 0 : 1);
  const gross = key === 'ee' && sample(live, 'gross', n, percent);
  const weights = key === 'pfe' && resamples(n);
  const differences = array(n);
  for (let j = 0; j < count; j++) {
    const x = a(j),
      y = b && b(j);
    if (gross) result.gross.push(meanInterval(gross(j)));
    if (weights) {
      const qa = tailQuantiles(x, weights, confidence);
      if (y) {
        const qb = tailQuantiles(y, weights, confidence);
        result.diff.push(percentile(qa.map((v, i) => v - qb[i])));
        result.base.push(percentile(qb));
      }
      result.live.push(percentile(qa));
    } else {
      result.live.push(meanInterval(x));
      if (y) {
        result.base.push(meanInterval(y));
        for (let p = 0; p < n; p++) differences[p] = x[p] - y[p];
        result.diff.push(meanInterval(differences, false));
      }
    }
  }
  return result;
}
