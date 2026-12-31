import { capFloor, swaption } from './lab-options.mjs';
// USD, years, decimal zero rates and coupons. Credit quotes and bumps are in bp.
// Each grid tick is an eighth of a year. Even ticks are reporting dates and
// odd ticks price default losses at quarterly interval midpoints.
export const rates = [0.25, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30];
export const credit = [0.5, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30];
const vec = (n) => new Float64Array(n);
const sum = (xs) => xs.reduce((a, b) => a + b, 0);
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);

export function discount(quotes, t) {
  if (t === 0) return 1;
  let i = rates.findIndex((x) => t <= x);
  if (i < 0) i = rates.length - 1;
  const a = rates[i - 1] ?? 0,
    b = rates[i];
  const w = (t - a) / (b - a);
  return Math.exp(-((1 - w) * a * (quotes[i - 1] ?? 0) + w * b * quotes[i]));
}

export function par(s, trade) {
  const { start, tenor } = trade;
  let annuity = 0;
  for (let t = start + 0.5; t <= start + tenor; t += 0.5) annuity += 0.5 * discount(s.zeros, t);
  return (discount(s.zeros, start) - discount(s.zeros, start + tenor)) / annuity;
}

export function initial() {
  const s = {
    zeros: [
      0.037, 0.037, 0.0355, 0.034, 0.0335, 0.0338125, 0.034, 0.034583333333, 0.035, 0.035416666667,
      0.035740740741, 0.036, 0.037, 0.0375, 0.0365,
    ],
    spreads: [48, 48, 54, 56, 60, 62.4, 480 / 7, 76.8, 87.2, 93.9, 102.6],
    recovery: 0.4,
    vol: 1,
    trades: [],
  };
  const swap = { kind: 'swap', id: 1, side: 1, amount: 100, start: 0, tenor: 10, set: 'A', on: true };
  s.trades.push({ ...swap, coupon: par(s, swap) });
  return s;
}

export const defaults = {
  paths: 4096,
  seed: 17,
  confidence: 0.95,
  horizon: 0,
  rateBump: 1,
  creditBump: 1,
  recoveryBump: 0.01,
  selected: 1,
  scope: 'all',
  buckets: false,
};

// Approximate credit triangle. Interpolate cumulative hazard, not spreads.
export function weights(spreads, recovery, quarters) {
  const lgd = 1 - recovery;
  const h = spreads.map((s, i) => (s * credit[i]) / (10000 * lgd));
  if (!(lgd > 0 && lgd <= 1) || h.some((v, i) => !Number.isFinite(v) || v < (h[i - 1] ?? 0) - 1e-14))
    return null;
  let previous = 0;
  return Array.from({ length: quarters }, (_, j) => {
    const t = (j + 1) / 4,
      i = credit.findIndex((x) => x >= t);
    const a = credit[i - 1] ?? 0,
      left = h[i - 1] ?? 0;
    const current = left + ((h[i] - left) * (t - a)) / (credit[i] - a);
    const w = -lgd * Math.exp(-previous) * Math.expm1(previous - current);
    previous = current;
    return Math.max(0, w);
  });
}

// xoshiro128** with a mixed seed. Path-major Box-Muller draws preserve the
// prefix when path count changes. Consume a full 30 years even for short books.
function uniform(seed) {
  function mix() {
    seed = (seed + 0x9e3779b9) | 0;
    let x = Math.imul(seed ^ (seed >>> 16), 0x21f0aaad);
    x = Math.imul(x ^ (x >>> 15), 0x735a2d97);
    return x ^ (x >>> 15);
  }
  let a = mix(),
    b = mix(),
    c = mix(),
    d = mix();
  return () => {
    const x = b * 5,
      y = Math.imul((x << 7) | (x >>> 25), 9);
    const t = b << 9;
    c ^= a;
    d ^= b;
    b ^= c;
    a ^= d;
    c ^= t;
    d = (d << 11) | (d >>> 21);
    return ((y >>> 0) + 0.5) / 4294967296;
  };
}

const B = (a, t) => -Math.expm1(-a * t) / a;
const J = (a, b, t) => (t - B(a, t) - B(b, t) + B(a + b, t)) / (a * b);

// Model means and initial factors are zero. Simulate the exact joint OU
// transition at dt=1/8. Expose optional common innovations for reference tests.
export function simulate(n, seed, vol, normals) {
  const a = 0.1,
    b = 0.3,
    s = 0.01 * vol,
    u = 0.008 * vol,
    rho = -0.3;
  const h = 1 / 8,
    da = Math.exp(-a * h),
    db = Math.exp(-b * h);
  const q = Math.sqrt(B(2 * a, h)),
    r = Math.sqrt(B(2 * b, h));
  const corr = (rho * B(a + b, h)) / (q * r),
    orth = Math.sqrt(1 - corr * corr);
  const x = vec(241 * n),
    y = vec(241 * n),
    money = vec(241 * n);
  const v = vec(241),
    ba = vec(241),
    bb = vec(241);
  for (let k = 0; k <= 240; k++) {
    const t = k * h;
    ba[k] = B(a, t);
    bb[k] = B(b, t);
    v[k] = s * s * J(a, a, t) + u * u * J(b, b, t) + 2 * rho * s * u * J(a, b, t);
  }
  const random = uniform(seed);
  for (let p = 0; p < n; p++) {
    money[p] = 1;
    let integral = 0;
    for (let k = 1; k <= 240; k++) {
      const i = k * n + p;
      let z1, z2;
      if (normals) [z1, z2] = normals[p][k - 1] ?? [0, 0];
      else {
        const radius = Math.sqrt(-2 * Math.log(random())),
          angle = 2 * Math.PI * random();
        z1 = radius * Math.cos(angle);
        z2 = radius * Math.sin(angle);
      }
      x[i] = da * x[i - n] + s * q * z1;
      y[i] = db * y[i - n] + u * r * (corr * z1 + orth * z2);
      integral += ((x[i - n] + y[i - n] + x[i] + y[i]) * h) / 2;
      money[i] = Math.exp(-integral - v[k] / 2); // multiply by P(0,t) at use
    }
  }
  const covariance = Array.from({ length: 241 }, (_, k) => {
    const t = k * h,
      q = Math.sqrt(B(2 * a, t)),
      r = Math.sqrt(B(2 * b, t));
    return { sx: s * q, sy: u * r, corr: k ? (rho * B(a + b, t)) / (q * r) : 0 };
  });
  return { n, x, y, money, v, ba, bb, covariance };
}

// Time-t leg values at every pre-maturity tick, before multiplying by
// notional and coupon. Aligned simple floating coupons telescope to two bonds.
// For the current unpaid coupon, retain the fixing observed on its reset path.
function legs(paths, df, trade, firstDF, midOnly) {
  const { n, x, y, ba, bb, v } = paths;
  const start = 8 * trade.start,
    end = start + 8 * trade.tenor;
  const annuity = vec(end * n),
    floating = vec(end * n);
  const reset = vec(n);
  const physical = trade.kind === 'payer' || trade.kind === 'receiver';
  function bond(k, m, output, scale, fixing = null) {
    const c = (df[m] / df[k]) * Math.exp((v[m - k] - v[m] + v[k]) / 2) * scale;
    const a = ba[m - k],
      b = bb[m - k],
      offset = k * n;
    for (let p = 0; p < n; p++) {
      const i = p + offset;
      output[i] += c * Math.exp(-a * x[i] - b * y[i]) * (fixing ? fixing[p] : 1);
    }
  }
  for (let k = 0; k < end; k++) {
    if (k >= start && k % 4 === 0) {
      const c = (df[k] / df[k + 4]) * Math.exp((v[k + 4] - v[k] - v[4]) / 2);
      for (let p = 0; p < n; p++)
        reset[p] = k === 0 ? 1 / firstDF : c * Math.exp(ba[4] * x[k * n + p] + bb[4] * y[k * n + p]);
    }
    if (midOnly && k !== 0 && k % 2 === 0 && !(physical && k === start)) continue;
    if (physical && k < start && paths.covariance[start].sx > 0) continue;
    const next = Math.max(start, k - (k % 4)) + 4;
    for (let m = next; m <= end; m += 4) bond(k, m, annuity, 0.5);
    if (k < start) bond(k, start, floating, 1);
    else bond(k, next, floating, 1, reset);
    bond(k, end, floating, -1);
  }
  return { annuity, floating };
}

const shifted = (xs, bp, bucket) =>
  xs.map((x, i) => (i === bucket || bucket === undefined ? x + bp : x));

function market(zeros) {
  return Float64Array.from({ length: 241 }, (_, i) => discount(zeros, i / 8));
}

function quantile(xs, q) {
  xs.sort();
  const h = q * (xs.length - 1),
    i = Math.floor(h);
  return xs[i] + (h - i) * (xs[Math.ceil(h)] - xs[i]);
}

export function stats(xs) {
  const mean = sum(xs) / xs.length;
  const ss = xs.reduce((s, x) => s + (x - mean) ** 2, 0);
  return { mean, se: Math.sqrt(ss / (xs.length * (xs.length - 1))) };
}

function groups(s, o) {
  const book = new Map();
  for (const t of s.trades) {
    if (
      !t.on ||
      (o.scope === 'trade' && t.id !== o.selected) ||
      (o.scope.startsWith('set:') && t.set !== o.scope.slice(4))
    )
      continue;
    const key = o.scope === 'gross' ? t.id : t.set;
    if (!book.has(key)) book.set(key, []);
    book.get(key).push(t);
  }
  return [...book.values()];
}

// Keep only one scenario's factor field per engine. LRU bounds aggregate
// schedule storage even for 20 different long-dated trades.
export class Engine {
  constructor() {
    this.cache = new Map();
    this.bytes = 0;
  }

  prepare(s, o, normals) {
    const key = [o.paths, o.seed, s.vol].join();
    if (key !== this.key || normals) {
      this.cache.clear();
      this.bytes = 0;
      this.key = normals ? null : key;
      this.paths = simulate(o.paths, o.seed, s.vol, normals);
    }
  }

  schedule(t, df, firstDF, midOnly, cache) {
    const option = t.kind && t.kind !== 'swap';
    if (option && !['cap', 'floor', 'payer', 'receiver'].includes(t.kind))
      throw Error('Unsupported instrument');
    const key = [
      t.kind,
      option ? t.coupon : null,
      t.start,
      t.tenor,
      firstDF,
      midOnly,
      ...df.filter((_, k) => k <= 8 * (t.start + t.tenor)),
    ].join();
    if (this.cache.has(key)) {
      const hit = this.cache.get(key);
      this.cache.delete(key);
      this.cache.set(key, hit);
      return hit;
    }
    let value;
    if (t.kind === 'cap' || t.kind === 'floor') {
      value = { floating: capFloor(this.paths, df, t, firstDF, midOnly) };
    } else {
      value = legs(this.paths, df, t, firstDF, midOnly);
      if (option) value = { floating: swaption(this.paths, df, t, value, midOnly) };
    }
    if (cache) {
      this.cache.set(key, value);
      this.bytes += value.floating.byteLength + (value.annuity?.byteLength ?? 0);
      while (this.bytes > 96 * 1024 ** 2) {
        const [oldest, item] = this.cache.entries().next().value;
        this.cache.delete(oldest);
        this.bytes -= item.floating.byteLength + (item.annuity?.byteLength ?? 0);
      }
    }
    return value;
  }

  evaluate(s, o, normals) {
    this.prepare(s, o, normals);
    const book = groups(s, o),
      n = o.paths;
    const end = Math.max(0, ...book.flat().map((t) => 4 * (t.start + t.tenor)));
    const horizon = o.horizon ? 4 * o.horizon : end;
    const length = Math.max(end, horizon) + 1;
    const ee = vec(length),
      ene = vec(length),
      gross = vec(length);
    const pfe = vec(length),
      de = vec(end),
      grossDE = vec(end),
      incremental = vec(end);
    const discounted = vec(end * n),
      exposure = vec(n),
      single = vec(end);
    const values = vec(2 * end * n),
      selected = vec(2 * end * n);
    const df = market(s.zeros);
    const pv = {};
    const { money } = this.paths;
    // Accumulate each legal set separately before taking positive parts.
    // Store group totals only until reduction, avoiding a cube per trade.
    const totalPositive = vec(end * n);
    const samples = { ee: totalPositive, ene: vec(end * n), gross: vec(end * n) };
    for (const trades of book) {
      values.fill(0);
      selected.fill(0);
      for (const t of trades) {
        const { annuity, floating } = this.schedule(t, df, df[4], false, true);
        const scale = t.side * t.amount * 1e6;

        for (let k = 0; k < floating.length / n; k++) {
          let pos = 0;
          const reportOffset = (k >> 1) * n;
          for (let i = k * n; i < (k + 1) * n; i++) {
            const mtm = scale * (floating[i] - (annuity ? t.coupon * annuity[i] : 0));
            values[i] += mtm;
            if (t.id === o.selected) selected[i] = mtm;
            if (!(k % 2)) samples.gross[i - reportOffset] += Math.max(mtm, 0);
            pos += Math.max(mtm, 0) * (k % 2 ? money[i] : 1);
          }
          if (k % 2) {
            grossDE[k >> 1] += (pos * df[k]) / n;
            if (t.id === o.selected) single[k >> 1] = (pos * df[k]) / n;
          } else gross[k >> 1] += pos / n;
        }
        pv[t.id] = scale * (floating[0] - (annuity ? t.coupon * annuity[0] : 0));
      }
      for (let k = 0; k < 2 * end; k++) {
        const j = k >> 1;
        for (let p = 0; p < n; p++) {
          const i = k * n + p,
            v = values[i],
            positive = Math.max(v, 0);
          if (k % 2) {
            const d = df[k] * money[i];
            discounted[j * n + p] += d * positive;
            de[j] += (d * positive) / n;
            incremental[j] += (d * (positive - Math.max(0, v - selected[i]))) / n;
          } else {
            totalPositive[j * n + p] += positive;
            samples.ene[j * n + p] += Math.max(-v, 0);
            ene[j] += Math.max(-v, 0) / n;
          }
        }
      }
    }
    for (let j = 0; j < end; j++) {
      exposure.set(totalPositive.subarray(j * n, (j + 1) * n));
      ee[j] = sum(exposure) / n;
      pfe[j] = quantile(exposure, o.confidence);
    }
    const running = vec(length);
    running[0] = ee[0];
    for (let j = 1; j < length; j++)
      running[j] = (running[j - 1] * (j - 1) + (ee[j - 1] + ee[j]) / 2) / j;
    const metrics = {
      clean: sum(Object.values(pv)),
      epe: running[horizon],
      peak: Math.max(...ee),
      peakDate: ee.indexOf(Math.max(...ee)) / 4,
      peakPfe: Math.max(...pfe),
    };
    const profiles = { ee, ene, pfe, running, gross };
    const notional = sum(book.flat().map((t) => t.amount)) * 1e6;
    const creditInputs = { discounted, grossDE, single, incremental };
    return reweight(s, o, { metrics, profiles, pv, de, notional, end, creditInputs, samples });
  }

  // Revalue signed net MtM on identical paths. Spot fixings are known at t=0
  // and held fixed for a risk bump. Market edits instead define a new market.
  rateRisk(s, o, base, bucket) {
    const { end, w, metrics } = base,
      n = o.paths,
      { money } = this.paths;
    const df = market(shifted(s.zeros, o.rateBump / 10000, bucket));
    const firstDF = discount(s.zeros, 0.5);
    let clean = 0;
    const bumpedDE = vec(end);
    const values = vec(end * n);
    for (const trades of groups(s, o)) {
      values.fill(0);
      for (const t of trades) {
        const { floating, annuity } = this.schedule(t, df, firstDF, true, bucket === undefined);
        const scale = t.side * t.amount * 1e6;
        clean += scale * (floating[0] - (annuity ? t.coupon * annuity[0] : 0));
        for (let j = 0; j < 4 * (t.start + t.tenor); j++) {
          for (let p = 0; p < n; p++) {
            const i = (2 * j + 1) * n + p;
            values[j * n + p] += scale * (floating[i] - (annuity ? t.coupon * annuity[i] : 0));
          }
        }
      }
      for (let j = 0; j < end; j++) {
        let loss = 0;
        for (let p = 0; p < n; p++) loss += Math.max(0, values[j * n + p]) * money[(2 * j + 1) * n + p];
        bumpedDE[j] += (df[2 * j + 1] * loss) / n;
      }
    }
    if (bucket === undefined) base.creditInputs.bumpedDE = bumpedDE;
    return {
      pv01: (clean - metrics.clean) / o.rateBump,
      ir01: (dot(bumpedDE, w) - dot(base.de, w)) / o.rateBump,
    };
  }
}

// Reuse discounted pathwise exposures for credit-only edits, including the
// paired error estimate. Keep the large path matrix inside the worker.
export function reweight(s, o, base) {
  const { discounted, grossDE, single, incremental, bumpedDE } = base.creditInputs;
  const { end, de } = base;
  const w = weights(s.spreads, s.recovery, end);
  if (!w) throw Error('Invalid credit curve. Check the spread nodes and recovery.');
  const losses = vec(o.paths);
  for (let j = 0; j < end; j++)
    for (let p = 0; p < o.paths; p++) losses[p] += w[j] * discounted[j * o.paths + p];
  const { mean: cva, se } = stats(losses);
  const grossCva = dot(grossDE, w),
    savings = Math.max(0, grossCva - cva);
  const metrics = {
    ...base.metrics,
    cva,
    se,
    adjusted: base.metrics.clean - cva,
    grossCva,
    savings,
    savedPct: grossCva ? (100 * savings) / grossCva : 0,
    standalone: dot(single, w),
    incremental: dot(incremental, w),
  };
  if (bumpedDE) metrics.ir01 = (dot(bumpedDE, w) - dot(de, w)) / o.rateBump;
  const profiles = { ...base.profiles, contributions: de.map((x, j) => x * w[j]) };
  return { ...base, metrics, profiles, losses, w, buckets: undefined };
}

export function creditRisk(s, o, base, bucket) {
  const price = (spreads, recovery) => {
    const w = weights(spreads, recovery, base.end);
    return w ? dot(base.de, w) : null;
  };
  const bump = o.creditBump;
  const up = price(shifted(s.spreads, bump, bucket), s.recovery);
  const rec = price(s.spreads, s.recovery + o.recoveryBump);
  return {
    cs01: up === null ? null : (up - dot(base.de, base.w)) / bump,
    recovery: rec === null ? null : (rec - dot(base.de, base.w)) / (100 * o.recoveryBump),
  };
}
