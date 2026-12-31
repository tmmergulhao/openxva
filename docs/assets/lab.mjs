import { initial, defaults, rates, credit, weights, par } from './lab-engine.mjs';
import { profile, curve, tenor, short, number, signed, cyan, pink } from './lab-charts.mjs';

const $ = (id) => document.getElementById(id);
const clone = structuredClone;
const worker = new Worker(new URL('./lab-worker.mjs', import.meta.url), { type: 'module' });
const sets = 'ABCDEFGHIJKLMNOPQRST'.split('');
const metrics = {
  ee: 'EE',
  ene: 'ENE',
  running: 'Running EPE',
  pfe: 'PFE',
  contributions: 'CVA by quarter',
};
const fields = {
  side: 'Position',
  kind: 'Option',
  amount: 'Notional',
  start: 'Start',
  tenor: 'Tenor',
  coupon: 'Rate',
  set: 'Netting set',
  on: 'Active',
};
const curves = { zeros: rates, spreads: credit };
const options = (xs) => xs.map(([v, t]) => `<option value="${v}">${t}</option>`).join('');
const isSwaption = (t) => t.kind === 'payer' || t.kind === 'receiver';
const tradeName = (id) => {
  const t = live.trades.find((t) => t.id === id) ?? base?.trades.find((t) => t.id === id);
  const name =
    { swap: 'IRS', payer: 'Swpt', receiver: 'Swpt', cap: 'Cap', floor: 'Floor' }[t?.kind] ?? 'Trade';
  return name + ' ' + String(id).padStart(2, '0');
};
const decimal = (v, d = 6) => +v.toFixed(d);
let live = initial(),
  base = null,
  o = { ...defaults },
  nextId = 2;
let data,
  request = 0,
  timer,
  fullTimer,
  metric = 'ee',
  bucketMetric = 'ir01';
let shifts = { zeros: 0, spreads: 0 };
const selected = () => live.trades.find((t) => t.id === o.selected);
const showError = (message) => {
  $('error').hidden = !message;
  $('error').textContent = message;
};
function status(text, ready = false) {
  $('status').textContent = text;
  $('status').classList.toggle('ready', ready);
}

// A preview and its reference always have the same path count. Ignore late
// responses from superseded edits, including delayed bucket results.
function price(preview = false) {
  clearTimeout(fullTimer);
  if (preview && timer) {
    fullTimer = setTimeout(() => price(), 240);
    return;
  }
  clearTimeout(timer);
  if (!preview) ++request;
  const paths = preview ? Math.min(1024, o.paths) : o.paths;
  status(preview ? 'Preview · ' + number(paths) : 'Calculating…');
  timer = setTimeout(
    () => {
      timer = null;
      const id = preview ? ++request : request;
      worker.postMessage({
        id,
        live,
        base,
        preview,
        band: $('bands').checked ? metric : null,
        percent: $('units').value === 'percent',
        options: { ...o, paths, buckets: !preview && $('buckets').open },
      });
    },
    preview ? 65 : 0,
  );
  if (preview) fullTimer = setTimeout(() => price(), 240);
}
worker.onerror = (e) => {
  status('Unavailable');
  showError(e.message || 'Serve the dashboard over HTTP to enable the calculation worker.');
};
worker.onmessage = ({ data: message }) => {
  if (message.id !== request) return;
  if (message.error) {
    showError(message.error);
    status('Check inputs');
    return;
  }
  data = message;
  const paths = data.live.paths;
  const loading = $('buckets').open && (!data.live.buckets || (data.base && !data.base.buckets));
  status(
    (paths === o.paths ? 'Live' : 'Preview') +
      ' · ' +
      number(paths) +
      ' paths' +
      (loading ? ' · Buckets…' : ''),
    !loading && !message.preview,
  );
  drawProfile();
  drawRisk();
};

function render() {
  showError('');
  book();
  controls();
  for (const key in curves) market(key);
  changes();
  price();
}

function summary(active) {
  const activeSets = new Set(active.map((t) => t.set)).size;
  $('summary').textContent =
    '$' +
    short(active.reduce((v, t) => v + t.amount * 1e6, 0)) +
    ' gross · ' +
    activeSets +
    ' netting set' +
    (activeSets === 1 ? '' : 's');
}
function book() {
  const trades = live.trades;
  if (!selected()) o.selected = trades[0]?.id ?? 0;
  const active = trades.filter((t) => t.on);
  const used = new Set([...trades, ...(base?.trades ?? [])].map((t) => t.set));
  $('count').textContent = active.length + ' active';
  $('portfolio').classList.toggle('with-options', trades.some(isSwaption));
  $('startHeading').textContent = trades.some(isSwaption) ? 'Start / expiry · y' : 'Start · y';
  $('add').disabled = trades.length >= 20;
  $('offset').disabled = trades.length >= 20 || !trades.length;
  summary(active);
  const scopes = [
    ['all', 'Portfolio'],
    ...(selected() ? [['trade', tradeName(o.selected)]] : []),
    ['gross', 'Unnetted'],
    ...[...used].sort().map((x) => ['set:' + x, 'Set ' + x]),
  ];
  if (!scopes.some(([k]) => k === o.scope)) o.scope = 'all';
  $('scope').innerHTML = options(scopes);
  $('scope').value = o.scope;
  $('book').innerHTML =
    trades
      .map((t) => {
        const name = tradeName(t.id);
        const labels = {
          ...fields,
          side: t.kind === 'swap' ? 'Fixed leg' : 'Position',
          coupon: t.kind === 'swap' ? 'Rate' : 'Strike',
          start: isSwaption(t) ? 'Expiry' : 'Start',
        };
        function field(key, min, max, step, xs) {
          const attrs = `aria-label="${name} ${labels[key]}" data-key="${key}"`;
          const v =
            key === 'side' && isSwaption(t)
              ? t.kind + ':' + t.side
              : key === 'coupon'
                ? decimal(t.coupon * 100, 5)
                : t[key];
          return (
            '<td data-label="' +
            {
              amount: 'USD m',
              coupon: labels.coupon + ' · %',
              start: labels.start + ' · y',
              tenor: 'Tenor · y',
              side: 'Position',
              set: 'Set',
            }[key] +
            '">' +
            (xs
              ? `<select ${attrs}>${options(xs).replace('value="' + v + '"', 'selected value="' + v + '"')}</select>`
              : `<input ${attrs} type="number" required min="${min}" max="${max}" step="${step}" value="${v}">`) +
            '</td>'
          );
        }
        return `<tr data-id="${t.id}" class="${t.on ? '' : 'disabled'} ${t.id === o.selected ? 'selected' : ''}">
      <td><div class="bar"><input type="checkbox" data-key="on" aria-label="Enable ${name}" ${t.on ? 'checked' : ''}>
      <button class="plain" data-action="select" title="Select trade">${name}</button></div></td>
      ${field(
        'side',
        0,
        0,
        0,
        t.kind === 'swap'
          ? [
              [1, 'Pay'],
              [-1, 'Receive'],
            ]
          : isSwaption(t)
            ? [
                ['payer:1', 'Buy payer'],
                ['receiver:1', 'Buy receiver'],
                ['payer:-1', 'Sell payer'],
                ['receiver:-1', 'Sell receiver'],
              ]
            : [
                [1, 'Buy'],
                [-1, 'Sell'],
              ],
      )}
      ${field('amount', 0.001, 100000, 'any')}${field('start', isSwaption(t) ? 0.5 : 0, 30 - t.tenor, 0.5)}
      ${field('tenor', 0.5, 30 - t.start, 0.5)}${field('coupon', -20, 50, 'any')}
      ${field(
        'set',
        0,
        0,
        0,
        sets.map((x) => [x, x]),
      )}
      <td><div class="bar"><button data-action="par" title="Set rate or strike to the underlying swap par rate">Par</button>
      <button data-action="copy" aria-label="Duplicate ${name}" title="Duplicate" ${trades.length >= 20 ? 'disabled' : ''}>⧉</button>
      <button data-action="delete" aria-label="Remove ${name}" title="Remove">×</button></div></td></tr>`;
      })
      .join('') || '<tr><td colspan="8">No trades. Choose a product and add a trade.</td></tr>';
}

function add(t) {
  if (live.trades.length >= 20) return;
  o.selected = nextId++;
  live.trades.push({ ...t, id: o.selected, on: true });
  o.scope = 'all';
  render();
}
$('add').onclick = () => {
  const kind = $('product').value;
  const t = {
    ...initial().trades[0],
    kind,
    start: kind === 'payer' ? 2 : 0,
    tenor: kind === 'swap' ? 10 : 5,
  };
  add({ ...t, coupon: par(live, t) });
};
$('offset').onclick = () => add({ ...selected(), side: -selected().side });
$('book').onclick = (e) => {
  const action = e.target.dataset.action;
  if (!action) return;
  o.selected = +e.target.closest('tr').dataset.id;
  const t = selected();
  if (action === 'copy') return add(t);
  if (action === 'delete') live.trades = live.trades.filter((x) => x !== t);
  if (action === 'par') t.coupon = par(live, t);
  render();
};
function editTrade(e, preview) {
  const input = e.target,
    key = input.dataset.key;
  if (!key || !input.validity.valid) return;
  const t = live.trades.find((x) => x.id === +input.closest('tr').dataset.id);
  if (key === 'side' && isSwaption(t)) {
    const [kind, direction] = input.value.split(':');
    t.kind = kind;
    t.side = +direction;
  } else
    t[key] =
      key === 'on'
        ? input.checked
        : key === 'set'
          ? input.value
          : +input.value / (key === 'coupon' ? 100 : 1);
  o.selected = t.id;
  if (preview) {
    changes();
    price(true);
  } else if (input.type === 'number') {
    // Preserve the active row so clicking another field commits and focuses in one step.
    const row = input.closest('tr');
    row.querySelector('[data-key=start]').max = 30 - t.tenor;
    row.querySelector('[data-key=tenor]').max = 30 - t.start;
    for (const r of $('book').rows) r.classList.toggle('selected', r === row);
    const active = live.trades.filter((x) => x.on);
    summary(active);
    $('scope').querySelector('[value=trade]').textContent = tradeName(t.id);
    changes();
    price();
  } else render();
}
$('book').oninput = (e) => {
  if (e.target.type === 'number') editTrade(e, true);
};
$('book').onchange = (e) => editTrade(e, false);
$('book').addEventListener('focusout', (e) => {
  if (e.target.validity && !e.target.validity.valid) {
    showError('Use a positive notional, a valid rate and half-year dates through year 30.');
    book();
  }
});
$('example').onchange = (e) => {
  const kind = e.target.value;
  if (!kind) return;
  const t = initial().trades[0];
  t.coupon = par(live, t);
  const examples = {
    one: [t],
    hedge: [t, { ...t, side: -1 }],
    forward: [{ ...t, start: 2, tenor: 5, coupon: par(live, { start: 2, tenor: 5 }) }],
    mixed: [
      t,
      { ...t, side: -1, amount: 80, tenor: 7, coupon: 0.0325 },
      { ...t, start: 2, tenor: 5, amount: 50, coupon: 0.0375, set: 'B' },
    ],
  };
  live.trades = examples[kind].map((x) => ({ ...x, id: nextId++ }));
  o.selected = live.trades[0].id;
  o.scope = 'all';
  e.target.value = '';
  render();
};

function changes() {
  $('comparison').hidden = !base;
  $('lock').querySelector('span').textContent = base ? 'Replace baseline' : 'Lock baseline';
  $('diffLabel').hidden = !base;
  if (!base) {
    $('diff').checked = false;
    return;
  }
  const items = [];
  function change(text, undo) {
    items.push({ text, undo });
  }
  for (const key in curves)
    curves[key].forEach((t, i) => {
      const d = (live[key][i] - base[key][i]) * (key === 'zeros' ? 10000 : 1);
      if (Math.abs(d) > 1e-9)
        change(tenor(t) + (key === 'zeros' ? ' rate ' : ' spread ') + signed(d, 3) + ' bp', () => {
          live[key][i] = base[key][i];
          shifts[key] = 0;
        });
    });
  if (live.recovery !== base.recovery)
    change(
      'Recovery ' + signed(100 * (live.recovery - base.recovery), 2) + ' pp',
      () => (live.recovery = base.recovery),
    );
  if (live.vol !== base.vol) change('Volatility ×' + live.vol, () => (live.vol = base.vol));
  const format = (k, x, t) =>
    k === 'coupon'
      ? number(x * 100, 5) + '%'
      : k === 'side'
        ? t.kind === 'swap'
          ? x === 1
            ? 'Pay'
            : 'Receive'
          : x === 1
            ? 'Buy'
            : 'Sell'
        : k === 'amount'
          ? '$' + x + 'm'
          : k === 'on'
            ? x
              ? 'On'
              : 'Off'
            : x;
  for (const t of live.trades) {
    const old = base.trades.find((v) => v.id === t.id);
    if (!old) change('+ ' + tradeName(t.id), () => (live.trades = live.trades.filter((v) => v !== t)));
    else
      for (const k in fields)
        if (t[k] !== old[k])
          change(
            tradeName(t.id) +
              ' ' +
              fields[k] +
              ' ' +
              format(k, old[k], old) +
              ' → ' +
              format(k, t[k], t),
            () => (t[k] = old[k]),
          );
  }
  base.trades.forEach((t, i) => {
    if (!live.trades.some((v) => v.id === t.id))
      change('Removed ' + tradeName(t.id), () => live.trades.splice(i, 0, clone(t)));
  });
  $('changes').replaceChildren();
  if (!items.length) $('changes').textContent = 'Edit a trade or drag a market quote to compare.';
  items.forEach(({ text, undo }) => {
    const b = document.createElement('button');
    b.textContent = text + ' ↶';
    b.title = 'Undo this change';
    b.onclick = () => {
      const previous = clone(live);
      undo();
      if (
        live.trades.length > 20 ||
        live.trades.some((t) => t.start + t.tenor > 30) ||
        !weights(live.spreads, live.recovery, 120)
      ) {
        live = previous;
        changes();
        return showError('Restore the related inputs first or restore the full baseline.');
      }
      render();
    };
    $('changes').append(b);
  });
}

$('lock').onclick = () => {
  base = clone(live);
  shifts = { zeros: 0, spreads: 0 };
  render();
};
$('restore').onclick = () => {
  live = clone(base);
  shifts = { zeros: 0, spreads: 0 };
  o.scope = 'all';
  render();
};
$('unlock').onclick = () => {
  base = null;
  render();
};
$('reset').onclick = () => {
  base = null;
  live = initial();
  o = { ...defaults };
  nextId = 2;
  metric = 'ee';
  shifts = { zeros: 0, spreads: 0 };
  $('units').value = 'usd';
  $('netting').checked = true;
  $('bands').checked = false;
  $('product').value = 'swap';
  $('buckets').open = false;
  render();
};
$('help').onclick = () => $('method').showModal();

function drawProfile() {
  if (!data) return;
  const name = metric === 'pfe' ? 'PFE ' + number(o.confidence * 100, 1) + '%' : metrics[metric];
  $('netting').parentElement.hidden = metric !== 'ee' || $('diff').checked;
  profile($('plot'), $('legend'), data, {
    metric,
    name,
    percent: $('units').value === 'percent',
    diff: $('diff').checked,
    netting: $('netting').checked,
    bands: $('bands').checked,
  });
  const m = data.live.metrics;
  $('net').innerHTML = `<span>Gross CVA <b>$${short(m.grossCva)}</b></span>
    <span>Netted CVA <b>$${short(m.cva)}</b></span>
    <span>Netting benefit <b>$${short(Math.max(m.savings, 0))} · ${number(Math.max(m.savedPct, 0), 1)}%</b></span>`;
}
$('scope').onchange = (e) => {
  o.scope = e.target.value;
  price();
};
function refreshProfile() {
  if ($('bands').checked) price();
  else drawProfile();
}
for (const id of ['units', 'bands']) $(id).onchange = refreshProfile;
for (const id of ['netting', 'diff']) $(id).onchange = drawProfile;
$('buckets').ontoggle = () => price();

function drawRisk() {
  const m = data.live.metrics,
    b = data.base?.metrics;
  $('headline').innerHTML = `<small>UNILATERAL CVA</small><strong>$${number(m.cva)}</strong>
    <span class="caption">± $${number(m.se)} MC error${b ? ' · Δ ' + signed(m.cva - b.cva) + ' ± ' + number(data.paired) : ''}</span>`;
  const groups = [
    [
      ['clean', 'Clean PV'],
      ['cva', 'CVA'],
      ['adjusted', 'Adjusted PV'],
    ],
    [
      ['epe', o.horizon ? tenor(o.horizon) + ' EPE' : 'Lifetime EPE'],
      ['peak', 'Peak EE'],
      ['peakDate', 'Peak date'],
      ['peakPfe', 'Peak PFE ' + number(100 * o.confidence, 1) + '%'],
    ],
    [
      ['pv01', 'PV01 / bp'],
      ['ir01', 'CVA IR01 / bp'],
      ['cs01', 'CVA CS01 / bp'],
      ['recovery', 'CVA rec. / pp'],
    ],
    [
      ['standalone', selected() ? tradeName(o.selected) + ' CVA' : 'Trade CVA'],
      ['incremental', 'Incremental CVA'],
      ['savings', 'Netting benefit'],
    ],
  ];
  const head =
    '<tr><th>Metric</th>' +
    (b ? '<th class="base">Base</th>' : '') +
    '<th>Live</th>' +
    (b ? '<th>Δ</th>' : '') +
    '</tr>';
  $('metrics').innerHTML =
    head +
    groups
      .map((rows) =>
        rows
          .map(([key, title], i) => {
            const cell = (v, cls = '') => {
              if (v === null) return '<td title="Invalid shock">—</td>';
              if (Math.abs(v) < 0.000001) v = 0;
              const prefix = cls === 'delta' && v > 0 ? '+' : '';
              const text =
                key === 'peakDate'
                  ? number(v, 2) + 'Y'
                  : b
                    ? short(v)
                    : number(v, rows === groups[2] ? 2 : 0);
              return `<td class="${cls}" title="${number(v, 4)}">${prefix + text}</td>`;
            };
            return `<tr class="${key} ${i === 0 ? 'group' : ''} ${i === rows.length - 1 ? 'end' : ''}"><th>${title}</th>
      ${b ? cell(b[key], 'base') : ''}${cell(m[key])}${b ? cell(m[key] === null || b[key] === null ? null : m[key] - b[key], 'delta') : ''}</tr>`;
          })
          .join(''),
      )
      .join('');
  if ($('buckets').open) drawBuckets();
}

function drawBuckets() {
  const box = $('bucketChart'),
    a = data.live.buckets,
    b = data.base?.buckets;
  if (!a || (data.base && !b)) {
    box.textContent = 'Repricing individual tenors…';
    return;
  }
  const key = bucketMetric === 'cs01' ? 'spreads' : 'rows';
  const max = Math.max(0.001, ...[...a[key], ...(b?.[key] ?? [])].map((x) => Math.abs(x[bucketMetric])));
  const bar = (x, color) =>
    `<i style="background:${color};width:${(50 * Math.abs(x)) / max}%;margin-left:${50 + (50 * Math.min(0, x)) / max}%"></i>`;
  box.innerHTML =
    `<select aria-label="Bucket sensitivity">${options([
      ['ir01', 'CVA IR01'],
      ['pv01', 'PV01'],
      ['cs01', 'CVA CS01'],
    ])}</select>
    <span class="caption">USD / bp · Live${b ? ' / <span class="base">Base</span>' : ''}</span>` +
    a[key]
      .map((row, i) => {
        const x = row[bucketMetric],
          y = b?.[key][i][bucketMetric];
        const show = (v) => (v === null ? '—' : number(Math.abs(v) < 0.005 ? 0 : v, 2));
        return `<div class="bucket"><span>${tenor(row.t)}</span><div>${bar(x, cyan)}${b ? bar(y, pink) : ''}</div>
        <span>${show(x)}${b ? ' / <span class="base">' + show(y) + '</span>' : ''}</span></div>`;
      })
      .join('');
  const select = box.querySelector('select');
  select.value = bucketMetric;
  select.onchange = () => {
    bucketMetric = select.value;
    drawBuckets();
  };
}

function drawCurve(key) {
  const isRate = key === 'zeros',
    scale = isRate ? 100 : 1,
    values = live[key].map((v) => v * scale);
  const el = $(key + 'Chart');
  const edit = (i, v) => {
    if (v < (isRate ? -10 : 0) || v > (isRate ? 25 : 5000)) {
      showError(
        isRate ? 'Zero rates must be between −10% and 25%.' : 'Spreads must be between 0 and 5,000 bp.',
      );
      return live[key][i] * scale;
    }
    const next = decimal(v, isRate ? 5 : 4);
    const previous = live[key][i];
    live[key][i] = next / scale;
    if (!isRate && !weights(live.spreads, live.recovery, 120)) {
      live[key][i] = previous;
      showError('Invalid spread. Spread × maturity must not decrease with tenor.');
      return previous * scale;
    }
    showError('');
    $(key + 'q' + i).value = next;
    changes();
    drawCurve(key);
    price(true);
    return next;
  };
  curve(
    el,
    curves[key],
    values,
    base?.[key].map((v) => v * scale),
    isRate,
    edit,
    () => {
      drawCurve(key);
      price();
    },
  );
  return edit;
}

function market(key) {
  const isRate = key === 'zeros',
    section = $(key),
    title = isRate ? 'USD yield curve' : 'Credit curve';
  const open = section.querySelector('details')?.open;
  const quotes = curves[key]
    .map(
      (t, i) => `<label>${tenor(t)}
    <input type="number" step="any" required aria-label="${tenor(t)} ${isRate ? 'zero rate (%)' : 'spread (bp)'}" id="${key}q${i}" value="${decimal(live[key][i] * (isRate ? 100 : 1))}"></label>`,
    )
    .join('');
  section.innerHTML = `<div class="bar title"><h2>${title}</h2><span class="tag">${isRate ? '%' : 'bp'}</span>
    <button class="plain push" data-reset>Reset</button>
    ${base ? '<button class="plain" data-base>Restore base</button>' : ''}</div>
    <div class="caption">${isRate ? 'Continuous zero rates' : 'Approximate credit spreads'} · Drag nodes vertically</div>
    <div class="chart" id="${key}Chart"></div>
    <div class="bar foot"><label>Parallel shift <input aria-label="${title} shift" type="range" min="-100" max="100" value="${shifts[key]}"></label>
      <label><input aria-label="${title} shift in bp" type="number" min="-100" max="100" step="1" value="${shifts[key]}">bp</label>
      ${isRate ? '' : '<label class="push">Recovery <input aria-label="Recovery (%)" id="recovery" type="number" min="0" max="99" step="any" value="' + decimal(live.recovery * 100) + '">%</label>'}
    </div>
    <details ${open ? 'open' : ''}><summary>Edit ${curves[key].length} quotes</summary><div class="quotes">${quotes}</div></details>`;
  section.querySelector('[data-reset]').onclick = () => {
    live[key] = initial()[key];
    shifts[key] = 0;
    render();
  };
  if (base)
    section.querySelector('[data-base]').onclick = () => {
      live[key] = clone(base[key]);
      shifts[key] = 0;
      render();
    };
  drawCurve(key);
  curves[key].forEach((_, i) => {
    const input = $(key + 'q' + i);
    input.onchange = () => {
      if (input.value === '') input.value = decimal(live[key][i] * (isRate ? 100 : 1));
      else input.value = decimal(drawCurve(key)(i, +input.value));
      price();
    };
  });
  const [slider, step] = section.querySelectorAll('.foot input');
  function shift(value) {
    const xs = live[key].map((x) => x + (value - shifts[key]) / (isRate ? 10000 : 1));
    if (
      (!isRate && !weights(xs, live.recovery, 120)) ||
      xs.some((x) => (isRate ? x < -0.1 || x > 0.25 : x > 5000))
    ) {
      showError('Shift outside valid market range. Check the quotes.');
      slider.value = step.value = shifts[key];
      return;
    }
    showError('');
    shifts[key] = value;
    live[key] = xs;
    slider.value = step.value = value;
    xs.forEach((v, i) => ($(key + 'q' + i).value = decimal(v * (isRate ? 100 : 1))));
    drawCurve(key);
    changes();
    price(true);
  }
  slider.oninput = () => shift(+slider.value);
  slider.onchange = () => price();
  step.onchange = () => {
    if (step.validity.valid) shift(+step.value);
    else step.value = shifts[key];
  };
  if (!isRate)
    $('recovery').onchange = (e) => {
      if (!e.target.validity.valid || !e.target.value) {
        e.target.value = decimal(live.recovery * 100);
        return;
      }
      live.recovery = +e.target.value / 100;
      changes();
      price();
    };
}

function segments(id, choices, active, select) {
  const el = $(id);
  el.innerHTML = Object.entries(choices)
    .map(
      ([k, label]) =>
        `<button data-value="${k}" aria-pressed="${k === String(active)}">${label}</button>`,
    )
    .join('');
  el.onclick = (e) => {
    const v = e.target.dataset.value;
    if (v !== undefined) {
      segments(id, choices, v, select);
      select(v);
    }
  };
}
function controls() {
  segments('tabs', metrics, metric, (k) => {
    metric = k;
    refreshProfile();
  });
  segments('presets', { 0.5: 'Low volatility', 1: 'Base', 1.5: 'High volatility' }, live.vol, (k) => {
    live.vol = +k;
    controls();
    changes();
    price();
  });
  $('params').textContent =
    'α₁ 0.10   ·   α₂ 0.30   ·   σ₁ ' +
    live.vol.toFixed(2) +
    '%   ·   σ₂ ' +
    (0.8 * live.vol).toFixed(2) +
    '%   ·   ρ −0.30';
  const config = [
    [
      'paths',
      'Paths',
      [
        [1024, '1,024'],
        [4096, '4,096'],
        [16384, '16,384'],
      ],
    ],
    ['seed', 'Seed', null, 0, 4294967295, 1],
    ['confidence', 'PFE · %', null, 90, 99, 0.1, 100],
    [
      'horizon',
      'EPE horizon',
      [
        [0, 'Lifetime'],
        [1, '1Y'],
        [5, '5Y'],
        [-1, 'Custom…'],
      ],
    ],
    ['rateBump', 'Rate bump · bp', null, 0.01, 100, 'any'],
    ['creditBump', 'Credit bump · bp', null, 0.01, 100, 'any'],
    ['recoveryBump', 'Rec. bump · pp', null, 0.01, 99, 'any', 100],
  ];
  const custom = ![0, 1, 5].includes(o.horizon);
  if (custom) config.splice(4, 0, ['horizon', 'Years', null, 0.25, 30, 0.25]);
  $('settings').innerHTML = config
    .map(([k, label, xs, min, max, step, scale = 1]) => {
      const control = xs
        ? `<select data-opt="${k}">${options(xs).replace('value="' + (k === 'horizon' && custom ? -1 : o[k]) + '"', 'selected value="' + (k === 'horizon' && custom ? -1 : o[k]) + '"')}</select>`
        : `<input required type="number" min="${min}" max="${max}" step="${step}" data-opt="${k}" data-scale="${scale}" value="${decimal(o[k] * scale)}">`;
      return '<label>' + label + control + '</label>';
    })
    .join('');
  $('settings').onchange = (e) => {
    const input = e.target,
      k = input.dataset.opt;
    if (!input.validity.valid) {
      controls();
      return;
    }
    o[k] = +input.value === -1 ? 2 : +input.value / +(input.dataset.scale || 1);
    controls();
    price();
  };
}
new ResizeObserver(() => {
  drawProfile();
  for (const key in curves) drawCurve(key);
}).observe(document.querySelector('main'));
render();
