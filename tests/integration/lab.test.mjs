import { bands } from '../../docs/assets/lab-bands.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  Engine,
  initial,
  defaults,
  simulate,
  weights,
  creditRisk,
} from '../../docs/assets/lab-engine.mjs';

const options = { ...defaults, paths: 256 };
const engine = new Engine();
const run = (s, o = {}) => engine.evaluate(s, { ...options, ...o });
const near = (x, y) => assert.ok(Math.abs(x - y) < 1e-6, [x, y].join(' vs '));

test('at par, deterministic replay, zero hazard and precision prefix', () => {
  const s = initial(),
    a = run(s);
  near(a.metrics.clean, 0);
  assert.deepEqual(a, run(s));
  assert.deepEqual(run(s, { paths: 512 }).losses.slice(0, 256), a.losses);
  s.spreads.fill(0);
  const b = run(s);
  near(b.metrics.cva, 0);
  assert.deepEqual(b.profiles.ee, a.profiles.ee);
  assert.equal(weights([80, 10], 0.4, 4), null);
  assert.equal(creditRisk(s, options, b, 0).cs01, null);
});

test('separate legal sets, gross view and incremental risk', () => {
  const s = initial(),
    first = run(s);
  const hedge = { ...s.trades[0], side: -1, id: 2 };
  s.trades.push(hedge);
  const a = run(s);
  near(a.metrics.cva, 0);
  near(a.metrics.peak, 0);
  near(a.metrics.peakPfe, 0);
  near(a.metrics.savings, a.metrics.grossCva);
  near(a.metrics.incremental, -run(s, { scope: 'trade', selected: 2 }).metrics.cva);
  hedge.set = 'B';
  const b = run(s);
  assert.deepEqual(b.profiles.ee, run(s, { scope: 'gross' }).profiles.ee);
  near(b.metrics.cva, a.metrics.grossCva);
  near(b.metrics.incremental, first.metrics.cva);
  hedge.on = false;
  assert.deepEqual(first, run(s));
  s.trades = [];
  near(run(s).metrics.cva, 0);
});

test('yield, horizon and percentile changes, zero volatility', () => {
  const s = initial(),
    a = run(s);
  const b = run(s, { confidence: 0.99, horizon: 1 });
  assert.ok(b.metrics.peakPfe > a.metrics.peakPfe);
  near(b.metrics.epe, a.profiles.running[4]);
  near(a.metrics.cva, b.metrics.cva);
  s.zeros[6] += 0.0025;
  assert.notDeepEqual(run(s).profiles.ee, a.profiles.ee);
  s.vol = 0;
  near(run(s).metrics.se, 0);
  s.vol = 1;
  s.zeros[6] -= 0.0025;
  near(run(s).metrics.cva, a.metrics.cva);
});

test('Gaussian factor moments and correlation at one year within six standard errors', () => {
  const n = 4096,
    { x, y } = simulate(n, 17, 1);
  for (const [a, b, sa, sb, r] of [
    [x, x, 0.1, 0.1, 1],
    [y, y, 0.3, 0.3, 1],
    [x, y, 0.1, 0.3, -0.3],
  ]) {
    const variance = (k) => ((k === 0.1 ? 0.01 : 0.008) ** 2 * -Math.expm1(-2 * k)) / (2 * k);
    const va = variance(sa),
      vb = variance(sb);
    const target = a === b ? va : (r * 0.01 * 0.008 * -Math.expm1(-sa - sb)) / (sa + sb);
    let m = 0,
      product = 0;
    for (let i = 8 * n; i < 9 * n; i++) {
      m += a[i] / n;
      product += (a[i] * b[i]) / n;
    }
    assert.ok(Math.abs(m) < 6 * Math.sqrt(va / n));
    assert.ok(Math.abs(product - target) < 6 * Math.sqrt((va * vb + target ** 2) / n));
  }
});

test('credit reweighting reproduces full repricing including pathwise losses and IR01', async () => {
  const { reweight } = await import('../../docs/assets/lab-engine.mjs');
  const s = initial();
  s.trades.push({ ...s.trades[0], side: -1, amount: 40, id: 2, tenor: 7 });
  const base = run(s);
  Object.assign(base.metrics, engine.rateRisk(s, options, base));
  s.spreads = s.spreads.map((v) => v + 20);
  s.recovery = 0.35;
  const updated = reweight(s, options, base);
  const reference = run(s);
  Object.assign(reference.metrics, engine.rateRisk(s, options, reference));
  assert.deepEqual(updated.metrics, reference.metrics);
  assert.deepEqual(updated.losses, reference.losses);
  assert.deepEqual(updated.profiles, reference.profiles);
});

test('paired bands vanish on replay, including bootstrap PFE and unequal notionals in percent', () => {
  const s = initial(),
    a = run(s);
  for (const key of ['ee', 'ene', 'running', 'pfe', 'contributions']) {
    const intervals = bands(a, a, key, false, 0.95);
    assert.ok(intervals.diff.every(([lo, hi]) => lo === 0 && hi === 0));
    assert.deepEqual(intervals.live, intervals.base);
    assert.ok(intervals.live.some(([lo, hi]) => hi > lo));
  }
  const b = structuredClone(s);
  b.trades[0].amount *= 2;
  const larger = run(b);
  const ee = bands(larger, a, 'ee', false, 0.95);
  assert.deepEqual(ee.base, ee.diff);
  assert.deepEqual(ee.gross, ee.live);
  assert.deepEqual(ee.live.at(-1), [0, 0]);
  assert.ok(bands(larger, a, 'ee', true, 0.95).diff.every(([lo, hi]) => lo === 0 && hi === 0));
});

test('running EPE and payer-minus-receiver bands account for covariance', () => {
  const s = initial(),
    a = run(s),
    n = options.paths;
  s.trades[0].side = -1;
  const b = run(s);
  const k = 8;
  const expected = (xs) => {
    const m = xs.reduce((a, b) => a + b, 0) / n;
    const h = 1.96 * Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / (n * (n - 1)));
    return [m - h, m + h];
  };
  const difference = [],
    running = [];
  for (let p = 0; p < n; p++) {
    difference.push(a.samples.ee[k * n + p] - b.samples.ee[k * n + p]);
    let area = 0;
    for (let j = 1; j <= k; j++) area += (a.samples.ee[(j - 1) * n + p] + a.samples.ee[j * n + p]) / 2;
    running.push(area / k);
  }
  const ee = bands(a, b, 'ee', false, 0.95).diff[k],
    epe = bands(a, b, 'running', false, 0.95).live[k];
  for (const i of [0, 1]) {
    near(ee[i], expected(difference)[i]);
    near(epe[i], expected(running)[i]);
  }
});

test('cap minus floor and payer minus receiver replicate a swap pathwise', () => {
  const s = initial();
  for (const start of [0, 2]) {
    const t = { ...s.trades[0], start, tenor: 3, coupon: 0.032 };
    s.trades = [t];
    const swap = run(s);
    for (const [long, short] of start === 0
      ? [['cap', 'floor']]
      : [
          ['cap', 'floor'],
          ['payer', 'receiver'],
        ]) {
      s.trades = [
        { ...t, kind: long },
        { ...t, id: 2, side: -1, kind: short },
      ];
      const result = run(s);
      const limit = long === 'cap' ? 1e-5 : 0.2;
      for (const key of ['ee', 'ene']) {
        result.samples[key].forEach((v, i) => assert.ok(Math.abs(v - swap.samples[key][i]) < limit));
      }
      assert.ok(Math.abs(result.metrics.cva - swap.metrics.cva) < limit);
      const risk = engine.rateRisk(s, options, result);
      s.trades = [t];
      const expected = engine.rateRisk(s, options, swap);
      assert.ok(Math.abs(risk.pv01 - expected.pv01) < limit);
      assert.ok(Math.abs(risk.ir01 - expected.ir01) < limit);
    }
  }
});

test('exercise is decided only at expiry and settled positions can subsequently lose value', () => {
  const s = initial(),
    t = s.trades[0];
  Object.assign(t, { start: 1, tenor: 3 });
  const swap = run(s);
  t.kind = 'payer';
  const option = run(s),
    n = options.paths;
  let losses = 0;
  for (let j = 0; j < option.end; j++) {
    for (let p = 0; p < n; p++) {
      const index = j * n + p,
        exercise = swap.samples.ee[4 * n + p] > 0;
      if (j < 4) {
        near(option.samples.ene[index], 0);
        continue;
      }
      for (const key of ['ee', 'ene'])
        near(option.samples[key][index], exercise ? swap.samples[key][index] : 0);
      if (option.samples.ene[index] > 0) losses++;
    }
  }
  assert.ok(losses > 0);
  for (const kind of ['payer', 'receiver', 'cap', 'floor']) {
    s.trades = [
      { ...t, kind },
      { ...t, kind, side: -1, id: 2 },
    ];
    const offset = run(s);
    near(offset.metrics.peak, 0);
    near(offset.metrics.cva, 0);
  }
});

test('one-period caplet matches a payer swaption through exercise, and today’s fixing stays known', () => {
  const s = initial(),
    t = s.trades[0];
  Object.assign(t, { kind: 'cap', start: 1, tenor: 0.5, coupon: 0.03 });
  const caplet = run(s);
  t.kind = 'payer';
  const swaption = run(s);
  caplet.profiles.ee.forEach((v, i) => assert.ok(Math.abs(v - swaption.profiles.ee[i]) < 0.1));
  t.kind = 'cap';
  t.start = 0;
  const cap = run(s);
  near(cap.metrics.clean, 1e8 * (1 - 1.015 * Math.exp(-0.037 * 0.5)));
  near(cap.profiles.pfe[0], cap.metrics.clean);
  near(engine.rateRisk(s, options, cap).pv01, cap.metrics.clean * Math.expm1(-0.00005));
  near(cap.profiles.ee[2], 0);
});
