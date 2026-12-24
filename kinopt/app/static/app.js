// KinOpt app: plain JavaScript, no build step. Every request carries the session token.
'use strict';

const TOKEN = new URLSearchParams(location.search).get('token') || '';
const STEPS = ['inputs', 'validation', 'configuration', 'run', 'results'];
const LABELS = {
  time_unit: 'Unit of the time headers', value_type: 'Value type', baseline: 'Baseline (intensities)',
  method: 'Solver', n_starts: 'Starts', prediction_transform: 'Prediction transform', loss_type: 'Loss',
  lower_bound: 'β lower bound', upper_bound: 'β upper bound', jitter_scale: 'Jitter of the starts',
  start_seed: 'Seed of the starting values', base_seed: 'First multistart seed',
  kinase_data_fallback: 'Kinases without data', scaling_method: 'Scaling',
  split_point: 'Split point (temporal scaling)', segment_points: 'Segment points (segmented scaling)',
  time_points: 'Time points (min)', n_jobs: 'Parallel workers (-1: all cores)',
  init_strategy: 'Multistart starting points', plots: 'Plots', fit_analysis: 'Fit analysis',
  report: 'HTML report and folders', loss_version: 'Loss version', control_protein: 'Protein of the control graph',
  baseline_share: 'Baseline share per site',
  alpha_uniform_strength: 'Penalty towards uniform α', beta_uniform_strength: 'Penalty towards uniform β',
  derivative_strength: 'Penalty on slopes over time',
};
const HELP = {
  value_type: 'KinOpt fits linear fold changes; log2 values are converted, intensities divided by their baseline',
  kinase_data_fallback: 'drop: only that kinase, and the site\'s other weights are flagged; error: the run stops; drop_sites: its sites are dropped',
  prediction_transform: 'none = x (default; negative predictions are flagged); clip = max(0, x) (default up to 0.10.0); softplus = log(1 + exp(x))',
  n_starts: 'starts of the multistart; the best feasible one is kept',
  loss_type: 'weighted is the default objective',
  loss_version: '2; 1 only reproduces runs of 0.10.0 and 0.11.0',
  control_protein: 'optional: accession or gene symbol of a protein with a fitted site, for the table control_dag',
  baseline_share: 'also fit the part of each site that does not change; needs scaling none',
  alpha_uniform_strength: 'optional strength above 0; empty: off. Pulls α towards 1/(kinases of the site); not with the baseline share',
  beta_uniform_strength: 'optional strength above 0; empty: off. Pulls β towards 1/(series of the kinase), for kinases with several series',
  derivative_strength: 'optional strength above 0; empty: off. Fits the slopes between successive times too',
};
const TABLES = [
  ['metrics', 'Objective and metrics'], ['convergence', 'Convergence'], ['multistart', 'Starts'],
  ['constraint_checks', 'Constraint checks'], ['edge_weights', 'α (kinase weights)'],
  ['regulator_weights', 'β (component weights)'], ['kkt_conditions', 'KKT'], ['kkt_multipliers', 'KKT multipliers'],
  ['prediction_check', 'Negative predictions'],
];

const state = { step: 'inputs', uploaded: {}, network: new Set(), validated: false, defaults: null, settings: {}, run: null,
  runState: null, results: null, table: 'metrics', timer: null };

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') e.className = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined && v !== false) e.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children.flat()) e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return e;
}

async function api(path, { method = 'GET', body = null, raw = null } = {}) {
  const headers = { 'X-KinOpt-Token': TOKEN };
  let payload = null;
  if (raw !== null) payload = raw;
  else if (body !== null) { headers['Content-Type'] = 'application/json'; payload = JSON.stringify(body); }
  const r = await fetch(path, { method, headers, body: payload });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `${r.status} ${r.statusText}`);
  return data;
}

function msg(target, kind, text) {
  const box = $(target);
  box.replaceChildren(text ? el('div', { class: `msg ${kind}`, role: kind === 'error' ? 'alert' : 'status' }, text) : '');
}

function fmt(v) {
  if (v === null || v === undefined) return 'null';
  if (typeof v === 'number') {
    if (Number.isInteger(v)) return String(v);
    const a = Math.abs(v);
    return a !== 0 && (a < 1e-3 || a >= 1e6) ? v.toExponential(4) : v.toPrecision(6).replace(/\.?0+$/, '');
  }
  if (typeof v === 'boolean') return v ? 'yes' : 'no';
  return String(v);
}

function table(columns, rows) {
  const head = el('tr', {}, columns.map((c) => el('th', { scope: 'col' }, c)));
  const body = rows.map((r) => el('tr', {}, r.map((v) => el('td', {
    class: v === null ? 'null' : typeof v === 'number' ? 'num' : '' }, fmt(v)))));
  return el('div', { class: 'tbl-wrap' }, el('table', { class: 'data' }, el('thead', {}, head), el('tbody', {}, body)));
}

// ------------------------------------------------------------------------------------------------ steps

const DECLARED = ['time_unit', 'value_type', 'baseline', 'kinase_data_fallback'];

function networkReady() {
  const n = state.network;
  return n.has('manifest.json') && ['nodes', 'edges'].every((t) => n.has(`${t}.parquet`) || n.has(`${t}.csv`));
}

function inputsReady() {
  return Boolean(state.uploaded.input1 && state.uploaded.ids && networkReady()
    && state.settings.time_unit && state.settings.value_type);
}

function refreshInputs() {
  $('#to-validation').disabled = !inputsReady();
  renderSteps();
}

function noteNetwork(name) {
  state.network.add(name);
  const other = name.endsWith('.parquet') ? name.replace('.parquet', '.csv') : name.replace('.csv', '.parquet');
  if (other !== name) state.network.delete(other);
  $('[data-status="network"]').textContent = [...state.network].sort().join(', ');
  $('#drop-network').classList.toggle('has', networkReady());
}

function reachable(step) {
  switch (step) {
    case 'inputs': return true;
    case 'validation': return inputsReady();
    case 'configuration': return state.validated;
    case 'run': return state.run !== null;
    case 'results': return state.runState === 'done';
    default: return false;
  }
}

function go(step) {
  if (!reachable(step)) return;
  state.step = step;
  for (const s of $$('[data-panel]')) s.hidden = s.dataset.panel !== step;
  renderSteps();
  if (step === 'results') loadResults();
  $('#main').focus?.();
}

function renderSteps() {
  for (const b of $$('#steps button')) {
    const s = b.dataset.step;
    b.disabled = !reachable(s);
    b.classList.toggle('current', s === state.step);
    b.classList.toggle('complete', STEPS.indexOf(s) < STEPS.indexOf(state.step) && reachable(s));
    if (s === state.step) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
  }
}

// ----------------------------------------------------------------------------------------------- inputs

async function upload(input) {
  const role = input.dataset.role;
  const status = $(`[data-status="${role}"]`);
  if (!input.files.length) return;
  state.validated = false;
  msg('#inputs-msg', '', '');
  for (const file of input.files) {
    status.textContent = `uploading ${file.name} …`;
    try {
      const r = await api(`/api/upload?role=${role}&filename=${encodeURIComponent(file.name)}`,
        { method: 'POST', raw: file });
      if (role === 'network') noteNetwork(file.name);
      else {
        state.uploaded[role] = r.path;
        status.textContent = `${file.name} → ${r.path} (${r.bytes.toLocaleString()} bytes)`;
        $(`#drop-${role}`).classList.add('has');
      }
    } catch (e) {
      if (role === 'network') status.textContent = [...state.network].sort().join(', ');
      else {
        delete state.uploaded[role];
        status.textContent = '';
        $(`#drop-${role}`).classList.remove('has');
      }
      msg('#inputs-msg', 'error', `${role}: ${e.message}`);
      break;
    }
  }
  refreshInputs();
}

// ------------------------------------------------------------------------------------------- validation

async function validate() {
  msg('#validation-msg', '', '');
  state.validated = false;
  try {
    const r = await api('/api/validate', { method: 'POST', body: {
      settings: changedSettings() } });
    const cov = r.coverage;
    $('#coverage').replaceChildren(...[
      ['Sites', cov.sites], ['Kinases', cov.kinases], ['Kinases with series', cov.kinases_with_series],
      ['Kinase–site edges', cov.edges], ['input1 rows', cov.input1_rows], ['Unresolved rows', cov.unresolved],
    ].map(([k, v]) => el('div', { class: 'stat' }, el('div', { class: 'k' }, k), el('div', { class: 'v' }, fmt(v)))));
    $('#checks').replaceChildren(table(['Status', 'Check', 'Count', 'Detail'], r.checks.map((c) => [c[1], c[0], c[2], c[3]])));
    for (const td of $$('#checks tbody tr td:first-child')) {
      const s = td.textContent; td.replaceChildren(el('span', { class: `badge ${s}` }, s));
    }
    state.validated = r.ok;
    if (r.ok) msg('#validation-msg', 'ok', 'The inputs pass every check.');
    else msg('#validation-msg', 'error', 'Fix the errors above and upload the files again.');
  } catch (e) {
    msg('#validation-msg', 'error', e.message);
  }
  $('#to-configuration').disabled = !state.validated;
  renderSteps();
}

// ---------------------------------------------------------------------------------------- configuration

const LISTS = new Set(['time_points', 'segment_points']);
const OPTIONAL_NUMBERS = new Set(['alpha_uniform_strength', 'beta_uniform_strength', 'derivative_strength']);

function field(name) {
  const d = state.defaults;
  const value = state.settings[name];
  const choices = d.choices[name];
  let input;
  if (choices) {
    input = el('select', { name }, value ? '' : el('option', { value: '', selected: true }, 'choose …'), choices.map((c) => el('option', { value: c, selected: c === value }, c)));
  } else if (typeof value === 'boolean') {
    input = el('select', { name }, el('option', { value: 'true', selected: value }, 'yes'),
      el('option', { value: 'false', selected: !value }, 'no'));
  } else if (LISTS.has(name) || Array.isArray(value)) {
    input = el('input', { name, type: 'text', value: (value || []).join(', '),
      placeholder: name === 'time_points' ? 'optional check, in minutes' : '' });
  } else if (OPTIONAL_NUMBERS.has(name)) {
    input = el('input', { name, type: 'number', value: value ?? '', step: 'any', min: '0', placeholder: 'off' });
  } else if (name === 'baseline') {
    input = el('input', { name, type: 'text', value: value ?? '', placeholder: 'intensities only: a time, or first' });
  } else {
    input = el('input', { name, type: 'number', value, step: Number.isInteger(value) ? '1' : 'any' });
  }
  input.addEventListener('change', () => readField(name, input));
  const help = name === 'method' ? d.method_help[value] : HELP[name];
  return el('label', {}, LABELS[name] || name, input, help ? el('span', { class: 'hint' }, help) : '');
}

function readField(name, input) {
  const def = state.defaults.values[name];
  const raw = input.value;
  if (OPTIONAL_NUMBERS.has(name)) state.settings[name] = raw.trim() === '' ? null : Number(raw);
  else if (typeof def === 'boolean') state.settings[name] = raw === 'true';
  else if (LISTS.has(name) || Array.isArray(def)) {
    state.settings[name] = raw.split(',').map((x) => x.trim()).filter((x) => x !== '').map(Number)
      .filter((x) => !Number.isNaN(x));
  }
  else if (typeof def === 'number') state.settings[name] = Number(raw);
  else state.settings[name] = raw;
  if (name === 'method') renderConfig();
  if (DECLARED.includes(name)) { state.validated = false; renderDeclared(); renderConfig(); refreshInputs(); }
}

function renderConfig() {
  const d = state.defaults;
  $('#basic').replaceChildren(...d.basic.filter((n) => !DECLARED.includes(n)).map(field));
  $('#advanced').replaceChildren(...d.advanced.filter((n) => !DECLARED.includes(n)).map(field));
}

function renderDeclared() {
  $('#declared').replaceChildren(...DECLARED.map(field));
}

function changedSettings() {
  const out = {};
  for (const [k, v] of Object.entries(state.settings)) {
    if (JSON.stringify(v) !== JSON.stringify(state.defaults.values[k])) out[k] = v;
  }
  return out;
}

// ------------------------------------------------------------------------------------------------- run

async function start() {
  msg('#config-msg', '', '');
  try {
    const r = await api('/api/run', { method: 'POST', body: {
      settings: changedSettings() } });
    state.run = r.run;
    state.runState = 'running';
    state.results = null;
    $('#run-lead').replaceChildren('Run ', el('code', {}, r.run), ' writes to ', el('code', {}, `runs/${r.run}/`), '.');
    msg('#run-msg', '', '');
    go('run');
    poll();
  } catch (e) {
    msg('#config-msg', 'error', e.message);
  }
}

async function poll() {
  clearTimeout(state.timer);
  if (!state.run) return;
  try {
    const s = await api(`/api/run/status?run=${encodeURIComponent(state.run)}`);
    state.runState = s.state;
    $('#run-state').className = `badge ${s.state}`;
    $('#run-state').textContent = s.state;
    $('#run-chip').replaceChildren(el('span', { class: `badge ${s.state}` }, `${s.run}: ${s.state}`));
    $('#run-progress-text').textContent = `${s.done} of ${s.total} starts finished · ${fmt(s.elapsed_s)} s`;
    $('#run-best').textContent = s.best === null ? '' : `best objective so far ${fmt(s.best)}`;
    $('#run-bar').style.width = `${s.total ? (100 * s.done) / s.total : 0}%`;
    const log = $('#log');
    const atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
    log.textContent = s.log.join('\n');
    if (atEnd) log.scrollTop = log.scrollHeight;
    $('#cancel').disabled = s.state !== 'running';
    $('#to-results').disabled = s.state !== 'done';
    if (s.state === 'failed') msg('#run-msg', 'error', s.error || 'The run failed.');
    if (s.state === 'cancelled') msg('#run-msg', 'warning', 'The run was cancelled.');
    if (s.state === 'done') msg('#run-msg', 'ok', `Finished: selected start ${s.selected_start}.`);
    renderSteps();
    if (s.state === 'running') state.timer = setTimeout(poll, 1000);
  } catch (e) {
    msg('#run-msg', 'error', e.message);
    state.timer = setTimeout(poll, 3000);
  }
}

async function cancel() {
  $('#cancel').disabled = true;
  try { await api('/api/run/cancel', { method: 'POST', body: { run: state.run } }); } catch (e) { msg('#run-msg', 'error', e.message); }
  poll();
}

// --------------------------------------------------------------------------------------------- results

async function loadResults() {
  if (!state.results) {
    try {
      state.results = await api(`/api/results?run=${encodeURIComponent(state.run)}`);
    } catch (e) {
      $('#results-lead').textContent = e.message;
      return;
    }
  }
  const r = state.results;
  $('#results-lead').replaceChildren('Run ', el('code', {}, r.run), ', selected start ', String(r.selected_start), '.');
  const metrics = r.tables.metrics ? Object.fromEntries(r.tables.metrics.rows.map((x) => [x[0], x[1] ?? x[2]])) : {};
  const conv = r.tables.multistart ? r.tables.multistart.rows : [];
  const keys = Object.keys(metrics);
  const objKey = keys.find((k) => k.startsWith('Objective')) || 'Objective';
  const kkt = r.tables.kkt_conditions ? r.tables.kkt_conditions.rows : [];
  const cons = r.tables.constraint_checks ? r.tables.constraint_checks.rows : [];
  $('#summary').replaceChildren(...[
    [objKey, metrics[objKey]], ['SSE', metrics.SSE], ['R-squared', metrics['R-squared']],
    ['Starts converged', `${conv.filter((x) => x[3]).length} of ${conv.length}`],
    ['Constraint checks passed', `${cons.filter((x) => x[4]).length} of ${cons.length}`],
    ['KKT conditions passed', `${kkt.filter((x) => x[3]).length} of ${kkt.length}`],
    ['Sites with a negative prediction', metrics['Sites with a negative prediction']],
  ].map(([k, v]) => el('div', { class: 'stat' }, el('div', { class: 'k' }, k), el('div', { class: 'v' }, fmt(v)))));
  const dl = $('#download');
  dl.href = `/api/bundle?run=${encodeURIComponent(r.run)}&token=${encodeURIComponent(TOKEN)}`;
  dl.textContent = `Download ${r.bundle}`;
  $('#tabs').replaceChildren(...TABLES.filter(([n]) => r.tables[n]).map(([n, label]) => el('button', {
    type: 'button', role: 'tab', 'aria-selected': n === state.table ? 'true' : 'false',
    onclick: () => { state.table = n; loadResults(); } }, label)));
  const t = r.tables[state.table];
  $('#table').replaceChildren(t ? table(t.columns, t.rows) : '');
}

// ------------------------------------------------------------------------------------------------- init

async function init() {
  const saved = localStorage.getItem('kinopt-theme');
  if (saved) document.documentElement.dataset.theme = saved;
  $('#theme').addEventListener('click', () => {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    localStorage.setItem('kinopt-theme', next);
  });
  for (const b of $$('#steps button')) b.addEventListener('click', () => go(b.dataset.step));
  for (const b of $$('[data-goto]')) b.addEventListener('click', () => go(b.dataset.goto));
  for (const i of $$('input[type=file]')) i.addEventListener('change', () => upload(i));
  $('#to-validation').addEventListener('click', () => { go('validation'); validate(); });
  $('#to-configuration').addEventListener('click', () => go('configuration'));
  $('#reset').addEventListener('click', () => { 
    const declared = Object.fromEntries(DECLARED.map((k) => [k, state.settings[k]]));
    state.settings = { ...structuredClone(state.defaults.values), ...declared }; renderConfig(); });
  $('#start').addEventListener('click', start);
  $('#cancel').addEventListener('click', cancel);
  $('#to-results').addEventListener('click', () => go('results'));
  try {
    const s = await api('/api/state');
    $('#workdir').textContent = s.workdir;
    state.defaults = s.defaults;
    state.settings = structuredClone(s.defaults.values);
    renderDeclared();
    renderConfig();
    for (const f of s.files) {
      if (f.startsWith('inputs/network/')) { noteNetwork(f.replace('inputs/network/', '')); continue; }
      const role = f.replace(/^inputs\//, '').replace(/\.csv$/, '');
      if (role === 'input1' || role === 'ids') {
        state.uploaded[role] = f;
        $(`[data-status="${role}"]`).textContent = `${f} (already in the working folder)`;
        $(`#drop-${role}`).classList.add('has');
      }
    }
    $('#to-validation').disabled = !inputsReady();
  } catch (e) {
    msg('#inputs-msg', 'error', e.message);
  }
  go('inputs');
}

document.addEventListener('DOMContentLoaded', init);
