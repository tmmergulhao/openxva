// Small responsive SVG charts. All values displayed here come from the worker
// or from validated numeric inputs. Curve maturities have fixed x coordinates.
export const cyan = '#65e4f4',
  pink = '#ff91c3',
  gold = '#ffc782',
  lilac = '#b6a3ff';
export const tenor = (t) => (t < 1 && t > 0 ? t * 12 + 'M' : t + 'Y');
export const number = (n, d = 0) => n.toLocaleString('en-US', { maximumFractionDigits: d });
export const signed = (x, d = 0) => (x > 0 ? '+' : '') + number(x, d);
export function short(x) {
  const a = Math.abs(x);
  return a >= 1e9
    ? number(x / 1e9, 2) + 'bn'
    : a >= 1e6
      ? number(x / 1e6, 2) + 'm'
      : a >= 1000
        ? number(x / 1000, 1) + 'k'
        : number(x, 2);
}
const line = (x, y, x2, y2, stroke = '#293750', dash = '') =>
  `<line x1="${x}" y1="${y}" x2="${x2}" y2="${y2}" stroke="${stroke}" stroke-dasharray="${dash}"/>`;
const label = (x, y, t, anchor = 'middle') =>
  `<text x="${x}" y="${y}" text-anchor="${anchor}">${t}</text>`;
function axes(el, min, max, format, market = false) {
  const left = 61,
    right = el.clientWidth - 21,
    top = 23,
    bottom = el.clientHeight - 27;
  if (max - min < 1e-9) {
    max += 1;
    if (market) min -= 1;
  }
  const step = (max - min) / 4;
  const y = (v) => bottom - ((bottom - top) * (v - min)) / (max - min);
  let svg = '';
  for (let i = 0; i <= 4; i++) {
    const v = min + step * i;
    svg += line(left, y(v), right, y(v)) + label(left - 10, y(v) + 4, format(v), 'end');
  }
  if (min < 0 && max > 0) svg += line(left, y(0), right, y(0), '#65718b', '3 3');
  return { left, right, top, bottom, y, svg };
}
const path = (pts, color, dash = '', width = 2.2) =>
  `<path d="M${pts.join(' L')}" fill="none" stroke="${color}" stroke-width="${width}" stroke-dasharray="${dash}" stroke-linejoin="round" stroke-linecap="round"/>`;
function tooltip(el, x, y, text) {
  const tip = el.querySelector('.tip');
  tip.hidden = false;
  tip.textContent = text;
  tip.style.left =
    Math.max(0, x + tip.offsetWidth + 14 > el.clientWidth ? x - tip.offsetWidth - 10 : x + 10) + 'px';
  tip.style.top = Math.max(0, Math.min(el.clientHeight - tip.offsetHeight, y - 22)) + 'px';
}
function draw(el, svg, title) {
  el.innerHTML = `<svg aria-label="${title}">${svg}</svg><div class="tip" hidden></div>`;
  el.onpointerleave = () => {
    el.querySelector('.tip').hidden = true;
    el.querySelector('.cursor')?.setAttribute('visibility', 'hidden');
  };
}

export function profile(el, legend, data, view) {
  const { live, base } = data;
  const { metric, name, percent, diff, netting } = view;
  const contributions = metric === 'contributions';
  const count = Math.max(1, live.end, base?.end ?? 0);
  const values = (result, key) =>
    Array.from({ length: count + (contributions ? 0 : 1) }, (_, j) => {
      const profile = result.profiles[key];
      let v = profile[j] ?? 0;
      if (key === 'running' && j > result.end) v = (profile[result.end] * result.end) / j;
      return percent ? (100 * v) / (result.notional || 1) : v;
    });
  const delta = (a, b) => a.map((x, i) => x - b[i]);
  const a = values(live, metric),
    b = base && values(base, metric);
  const compare = base && diff;
  const series = [
    { values: compare ? delta(a, b) : a, color: cyan, label: (compare ? 'Δ ' : 'Live · ') + name },
  ];
  if (base && !compare) series.push({ values: b, color: pink, label: 'Baseline', dash: '6 4' });
  const gross = netting && metric === 'ee' && !compare;
  if (gross) series.push({ values: values(live, 'gross'), color: gold, label: 'Unnetted', dash: '2 5' });
  const ranges = view.bands && data.band === metric && data.percent === percent ? data.ranges : null;
  if (ranges) {
    series[0].bounds = compare ? ranges.diff : ranges.live;
    if (base && !compare) series[1].bounds = ranges.base;
    if (gross) series.at(-1).bounds = ranges.gross;
  }
  const all = series.flatMap((s) => s.values.concat(s.bounds?.flat() ?? []));
  const lo = Math.min(0, ...all),
    hi = Math.max(0, ...all);
  const fmt = (x) => (percent ? number(x, 3) + '%' : short(x));
  let { left, right, top, bottom, y, svg } = axes(el, lo * 1.08, hi * 1.08, fmt);
  const x = (j) => left + ((right - left) * (j + (contributions ? 0.5 : 0))) / count;
  const interval =
    [1, 2, 4, 8, 12, 20, 40, 60, 120].find((n) => ((right - left) * n) / count >= 54) ?? 120;
  for (let j = 0; j <= count; j += interval) {
    const xx = left + ((right - left) * j) / count;
    svg += label(xx, bottom + 20, j === 0 ? '0' : tenor(j / 4));
  }
  const pts = (s) => s.values.map((v, i) => [x(i), y(v)]);
  const front = pts(series[0]);
  svg += `<defs><linearGradient id="area" x1="0" y1="0" x2="0" y2="1"><stop stop-color="${cyan}" stop-opacity=".28"/><stop offset="1" stop-color="${cyan}" stop-opacity=".015"/></linearGradient></defs>`;
  if (contributions) {
    const w = (right - left) / count;
    for (const [xx, yy] of front)
      svg += `<rect x="${xx - w * 0.4}" y="${Math.min(yy, y(0))}" width="${w * 0.8}" height="${Math.abs(y(0) - yy)}" fill="${cyan}" opacity=".55"/>`;
  } else {
    if (!ranges)
      svg += `<polygon points="${left},${y(0)} ${front.join(' ')} ${right},${y(0)}" fill="url(#area)"/>`;
    if (gross)
      svg += `<polygon points="${front.join(' ')} ${pts(series.at(-1)).reverse().join(' ')}" fill="${gold}" opacity=".14"/>`;
  }
  for (const s of series)
    if (s.bounds) {
      const lower = s.bounds.map(([lo], i) => [x(i), y(lo)]);
      const upper = s.bounds.map(([, hi], i) => [x(i), y(hi)]);
      svg += `<polygon class="mc-band" points="${upper.join(' ')} ${lower.reverse().join(' ')}" fill="${s.color}" opacity=".24"/>`;
    }
  for (const s of series) svg += path(pts(s), s.color, s.dash, s.dash ? 1.8 : 2.4);
  const peak = series[0].values.reduce((m, v, i, xs) => (Math.abs(v) > Math.abs(xs[m]) ? i : m), 0);
  const [px, py] = front[peak];
  if (!contributions && series[0].values[peak] !== 0) {
    const cx = Math.max(left + 52, Math.min(px, right - 55));
    svg +=
      line(px, py, px, y(0), cyan + '66', '4 4') +
      `<circle cx="${px}" cy="${py}" r="5" fill="${cyan}" stroke="#10263b" stroke-width="2"/>` +
      (py > top + 52 ? '' : label(cx, py - 12, fmt(series[0].values[peak]) + ' · ' + tenor(peak / 4)));
  }
  svg += `<g class="cursor" visibility="hidden">${line(0, top, 0, bottom, '#b6c9e0', '3 3')}</g>`;
  draw(el, svg, name + ' profile');
  el.onpointermove = (event) => {
    const rect = el.getBoundingClientRect();
    const j = Math.max(
      0,
      Math.min(
        front.length - 1,
        Math.round(
          ((event.clientX - rect.left - left) * count) / (right - left) - (contributions ? 0.5 : 0),
        ),
      ),
    );
    const cursor = el.querySelector('.cursor');
    cursor.setAttribute('visibility', 'visible');
    cursor.setAttribute('transform', 'translate(' + x(j) + ',0)');
    const full = (v) => (percent ? number(v, 4) + '%' : '$' + number(v));
    const rows = [
      contributions ? tenor(j / 4) + ' – ' + tenor((j + 1) / 4) : tenor(j / 4),
      ...series.flatMap((s) => [
        s.label + '  ' + full(s.values[j]),
        ...(s.bounds ? ['95%  ' + s.bounds[j].map(full).join(' – ')] : []),
      ]),
    ];
    if (base && !compare) rows.push('Δ  ' + full(a[j] - b[j]));
    if (gross) rows.push('Netting benefit  ' + full(series.at(-1).values[j] - a[j]));
    tooltip(el, x(j), event.clientY - rect.top, rows.join('\n'));
  };
  legend.innerHTML = series
    .map(
      (s) =>
        `<span><i style="border-color:${s.color};border-top-style:${s.dash ? 'dashed' : 'solid'}"></i>${s.label}</span>`,
    )
    .join('');
}

export function curve(el, tenors, values, base, isRate, edit, finish) {
  const color = isRate ? cyan : lilac;
  const format = (v) => number(v, isRate ? 3 : 1) + (isRate ? '%' : ' bp');
  const levels = values.concat(base ?? []);
  const pad = Math.max((Math.max(...levels) - Math.min(...levels)) * 0.28, isRate ? 0.1 : 10);
  const min = Math.min(...levels) - pad,
    max = Math.max(...levels) + pad;
  let { left, right, top, bottom, y, svg } = axes(el, min, max, format, true);
  const pos = (i) =>
    left +
    ((right - left) * (Math.sqrt(tenors[i]) - Math.sqrt(tenors[0]))) /
      (Math.sqrt(30) - Math.sqrt(tenors[0]));
  const points = (xs) => xs.map((v, i) => [pos(i), y(v)]);
  const labelIndices = [];
  for (let i = 0; i < tenors.length; i++) {
    if ((i === 0 || pos(i) - pos(labelIndices.at(-1)) > 32) && right - pos(i) > 30) labelIndices.push(i);
  }
  for (const i of [...labelIndices, tenors.length - 1])
    svg += label(pos(i), bottom + 20, tenor(tenors[i]));
  if (base) svg += path(points(base), pink, '5 4', 1.7);
  svg += path(points(values), color);
  values.forEach((v, i) => {
    svg += `<g class="point" data-node="${i}"><circle cx="${pos(i)}" cy="${y(v)}" r="4.6" stroke="${color}" stroke-width="2" fill="#101a2d"/><circle cx="${pos(i)}" cy="${y(v)}" r="10" fill="transparent"/></g>`;
  });
  draw(el, svg, isRate ? 'Zero rates' : 'Credit spreads');
  const show = (i, v) =>
    tooltip(
      el,
      pos(i),
      y(v),
      tenor(tenors[i]) + '  ' + format(v) + (base ? '\nBase  ' + format(base[i]) : ''),
    );
  el.onpointermove = (e) => {
    const node = e.target.closest('[data-node]');
    if (node) show(+node.dataset.node, values[+node.dataset.node]);
    else el.querySelector('.tip').hidden = true;
  };
  el.onpointerdown = (e) => {
    const node = e.target.closest('[data-node]');
    if (!node) return;
    e.preventDefault();
    const i = +node.dataset.node,
      startY = e.clientY;
    el.setPointerCapture(e.pointerId);
    // Keep the starting vertical scale constant throughout this gesture.
    const drag = (event) => {
      const value = values[i] + ((startY - event.clientY) * (max - min)) / (bottom - top);
      const next = edit(i, value);
      show(i, next);
    };
    el.addEventListener('pointermove', drag);
    el.onlostpointercapture = () => {
      el.removeEventListener('pointermove', drag);
      el.onlostpointercapture = null;
      finish();
    };
  };
}
