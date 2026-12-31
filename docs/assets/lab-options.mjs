// G2++ conditional option values per unit notional. All times here are integer
// eighth-year ticks. Position sign is applied by the portfolio engine.
const vec = (n) => new Float64Array(n);

// Tabulate the normal tail by Simpson integration from 10 back to zero.
// Cubic Hermite interpolation avoids loss of precision in the small tail.
const steps = 512;
const pdf = (x) => Math.exp((-x * x) / 2) / Math.sqrt(2 * Math.PI);
const tail = vec(10 * steps + 1),
  slope = vec(tail.length);
for (let i = tail.length - 2; i >= 0; i--) {
  slope[i] = -pdf(i / steps) / steps;
  tail[i] = tail[i + 1] + ((4 * pdf((i + 0.5) / steps)) / steps - slope[i] - slope[i + 1]) / 6;
}
function phi(x) {
  const a = Math.abs(x) * steps;
  if (a >= 10 * steps) return x > 0 ? 1 : 0;
  const i = Math.floor(a),
    t = a - i,
    u = 1 - t;
  const q =
    tail[i] * u * u * (1 + 2 * t) +
    tail[i + 1] * t * t * (1 + 2 * u) +
    t * u * (u * slope[i] - t * slope[i + 1]);
  return x < 0 ? q : 1 - q;
}

// The exercise-date forward measure changes the OU means only. Express
// each log bond price as a shift plus two independent standard normals.
// Rotate to place most variation in the first (analytically integrated) axis.
function loads(paths, horizon, term) {
  const { ba, bb, covariance } = paths;
  const { sx, sy, corr } = covariance[horizon];
  const x = ba[term] * sx + bb[term] * sy * corr;
  const y = bb[term] * sy * Math.sqrt(1 - corr * corr);
  return [0.8 * x + 0.6 * y, 0.8 * y - 0.6 * x];
}

function bond(paths, df, k, m) {
  const { n, v, x, y, ba, bb } = paths;
  const a = ba[m - k],
    b = bb[m - k],
    c = (df[m] / df[k]) * Math.exp((v[m - k] - v[m] + v[k]) / 2);
  return (p) => c * Math.exp(-a * x[k * n + p] - b * y[k * n + p]);
}

export function capFloor(paths, df, t, firstDF, midOnly) {
  // At reset S, the value of a bought caplet is [1 - (1 + K/2) P(S,T)]+.
  // Before reset use a lognormal bond under the S-forward measure.
  const n = paths.n,
    end = 8 * (t.start + t.tenor),
    cost = 1 + 0.5 * t.coupon;
  const values = vec(end * n),
    sign = t.kind === 'cap' ? 1 : -1;
  for (let reset = 8 * t.start; reset < end; reset += 4) {
    const pay = reset + 4;
    const fixingBond = bond(paths, df, reset, pay);
    for (let k = 0; k < pay; k++) {
      if (midOnly && k && k % 2 === 0) continue;
      const payment = bond(paths, df, k, pay);
      if (k >= reset) {
        // The floating rate has fixed, but the coupon remains until payment.
        for (let p = 0; p < n; p++) {
          const amount = 1 / (reset === 0 ? firstDF : fixingBond(p)) - cost;
          values[k * n + p] += payment(p) * Math.max(0, sign * amount);
        }
      } else {
        const start = bond(paths, df, k, reset);
        const sd = Math.hypot(...loads(paths, reset - k, 4));
        for (let p = 0; p < n; p++) {
          const a = start(p),
            b = cost * payment(p);
          const d = sd ? Math.log(a / b) / sd : 0;
          values[k * n + p] += sd
            ? Math.max(0, sign * (a * phi(sign * (d + sd / 2)) - b * phi(sign * (d - sd / 2))))
            : Math.max(0, sign * (a - b));
        }
      }
    }
  }
  return values;
}

// Six-point Gauss-Hermite rule, normalized for a standard normal.
const nodes = [
  -3.324257433552119, -1.8891758777537107, -0.6167065901925941, 0.6167065901925941, 1.8891758777537107,
  3.324257433552119,
];
const weights = [
  0.0025557844020562444, 0.08861574604191451, 0.4088284695560293, 0.4088284695560293,
  0.08861574604191451, 0.0025557844020562444,
];

// Solve sum(c_i exp(-beta_i z)) = 1. For negative coupons the last
// (redemption) term has the largest loading, so the crossing is still unique.
function boundary(c, beta) {
  let z = 0,
    lo = -10,
    hi = 10;
  for (let iter = 0; iter < 48; iter++) {
    let f = -1,
      d = 0;
    for (let i = 0; i < c.length; i++) {
      const term = c[i] * Math.exp(-beta[i] * z);
      f += term;
      d += term * beta[i];
    }
    if (Math.abs(f) < 1e-13 || hi - lo < 1e-11) break;
    if (f > 0) lo = z;
    else hi = z;
    const next = z + f / d;
    if (next < lo && lo === -10 && f < 0) {
      // Check the endpoint once before falling back to bisection.
      let value = -1;
      for (let i = 0; i < c.length; i++) value += c[i] * Math.exp(10 * beta[i]);
      if (value <= 0) return -10;
    }
    z = next > lo && next < hi ? next : (lo + hi) / 2;
  }
  return z;
}

export function swaption(paths, df, t, swap, midOnly) {
  const { n } = paths,
    expiry = t.start * 8,
    count = 2 * t.tenor;
  // At expiry E the payer is long [1 - sum_i c_i P(E,T_i)]+.
  // Under the E-forward measure each bond's mean is P(t,T_i)/P(t,E).
  const direction = t.kind === 'payer' ? 1 : -1,
    values = vec(swap.floating.length);
  const underlying = (i) => direction * (swap.floating[i] - t.coupon * swap.annuity[i]);
  // A physical exercise decision belongs to the expiry date. The holder
  // cannot abandon a subsequently negative swap. No future path is used
  // in the pre-expiry conditional expectation below.
  for (let p = 0; p < n; p++) {
    if (underlying(expiry * n + p) <= 0) continue;
    for (let i = expiry * n + p; i < values.length; i += n) values[i] = underlying(i);
  }
  for (let k = 0; k < expiry; k++) {
    if (midOnly && k && k % 2 === 0) continue;
    const discount = bond(paths, df, k, expiry);
    const beta = vec(count),
      drift = vec(count),
      leg = vec(count),
      c = vec(count);
    const factors = nodes.map(() => vec(count));
    const payments = [];
    for (let i = 0; i < count; i++) {
      const term = (i + 1) * 4,
        [a, b] = loads(paths, expiry - k, term);
      beta[i] = a;
      drift[i] = Math.exp(-0.5 * a * a);
      payments.push(bond(paths, df, k, expiry + term));
      for (let j = 0; j < nodes.length; j++) factors[j][i] = Math.exp(-b * nodes[j] - 0.5 * b * b);
    }
    for (let p = 0; p < (k === 0 ? 1 : n); p++) {
      const D = discount(p);
      if (beta[count - 1] === 0) {
        values[k * n + p] = Math.max(0, underlying(k * n + p));
        continue;
      }
      for (let i = 0; i < count; i++)
        leg[i] = ((0.5 * t.coupon + (i === count - 1 ? 1 : 0)) * payments[i](p)) / D;
      let pv = 0;
      for (let j = 0; j < nodes.length; j++) {
        for (let i = 0; i < count; i++) c[i] = leg[i] * factors[j][i] * drift[i];
        const z = boundary(c, beta);
        let payoff = phi(-direction * z);
        for (let i = 0; i < count; i++)
          payoff -= leg[i] * factors[j][i] * phi(-direction * (z + beta[i]));
        pv += weights[j] * direction * payoff;
      }
      values[k * n + p] = Math.max(0, D * pv);
    }
    if (k === 0) values.fill(values[0], 0, n);
  }
  return values;
}
