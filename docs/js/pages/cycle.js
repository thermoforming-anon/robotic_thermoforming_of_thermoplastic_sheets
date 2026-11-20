// Page 1, forming cycle: replay of the runs of Sec. VI in the 3D cell, with the measured quantities over time.
import { CellScene } from '../lib/cell3d.js';
import { chiMap, demandMap, drawBar, errorMap, sheetMap } from '../lib/colormap.js';
import { LinePlot } from '../lib/plot.js';
import { loadCell, loadRun, PHASE_LABEL, PHASES } from '../lib/runs.js';
import { initPage, loadData } from '../lib/shell.js';
import { alpha, onThemeChange, palette } from '../lib/theme.js';
import { button, card, clock, fmt, h, label, readouts, segmented, select, seriesLegend, toast, toggle } from '../lib/ui.js';

await initPage();
const data = await loadData();
const runsByKey = Object.fromEntries(data.runs.map((r) => [r.key, r]));
const SCENARIOS = ['fold_petg', 'zfold_pmma', 'twist_pc', 'arc_pvc', 'diagonal_pla'];
const SHORT = { fold_petg: 'PETG fold', zfold_pmma: 'PMMA Z-fold', twist_pc: 'PC twist', arc_pvc: 'PVC arc', diagonal_pla: 'PLA plate' };
// playback speed per phase in "auto" (as in the paper video): forming is short, cooling is long
const AUTO = { form: 3, hold: 12, cool: 24, released: 10 };

const params = new URLSearchParams(location.search);
const state = {
    key: runsByKey[params.get('run')] ? params.get('run') : 'fold_petg',
    t: Math.max(0, Number(params.get('t')) || 0), playing: false, speed: 'auto', color: 'T', follow: true, run: null, token: 0,
};

// ------------------------------------------------------------------ layout
const ws = document.getElementById('workspace');
const top = card('Simulation run', '');
const scenarioSeg = segmented({ options: SCENARIOS.map((k) => ({ value: k, label: SHORT[k] })), value: baseOf(state.key), onChange: (k) => choose(k) });
const variantSel = select({ options: [{ value: 'fold_petg', label: 'full controller' }], value: state.key, onChange: (k) => choose(k) });
variantSel.el.style.width = 'auto';
variantSel.el.style.minWidth = '230px';
const playButton = button('▶ Play', () => togglePlay(), { primary: true });
const restartButton = button('↺ Restart', () => { seek(0); });
const speedSeg = segmented({ options: [{ value: 'auto', label: 'auto', title: 'faster in the long phases' }, { value: 1, label: '1×' }, { value: 5, label: '5×' }, { value: 20, label: '20×' }],
    value: 'auto', onChange: (v) => { state.speed = v; } });
const clockEl = h('span', { class: 'clock' }, '0:00');
top.body.append(
    h('div', { class: 'toolbar' }, scenarioSeg.el, variantSel.el),
    h('div', { class: 'toolbar' }, playButton, restartButton, h('span', { class: 'toolbar-divider' }), speedSeg.el, clockEl,
        h('span', { class: 'hint', id: 'runNote' }, '')),
);
const timeline = h('canvas', { class: 'timeline', 'aria-label': 'Timeline: click or drag to move in time' });
top.body.append(timeline);

const viewCard = card('Simulated cell', 'drag to orbit, scroll to zoom');
const view = h('div', { class: 'view3d tall' });
const viewToolbar = h('div', { class: 'view-toolbar' },
    button('Sheet', () => scene?.frameView('close'), { small: true }), button('Cell', () => scene?.frameView('cell'), { small: true }),
    button('Top', () => scene?.frameView('top'), { small: true }));
const legend3d = h('div', { class: 'view3d-legend' });
const barWrap = h('div', { class: 'colorbar' });
const barCanvas = h('canvas');
const barLabels = h('div', { class: 'colorbar-labels' });
barWrap.append(h('div', { class: 'colorbar-title', id: 'barTitle' }, ''), barCanvas, barLabels);
const phaseBadge = h('div', { class: 'phase-badge' }, '');
const loading = h('div', { class: 'view3d-hint' }, 'loading the run…');
view.append(viewToolbar, legend3d, barWrap, phaseBadge, loading);
viewCard.body.append(view);

const rail = h('div', { class: 'rail' });
const now = card('Now', '');
const ro = readouts([
    { key: 'phase', label: 'phase' }, { key: 'err', label: 'feature error [mm]' }, { key: 'temp', label: 'forming region [°C]' },
    { key: 'xi', label: 'in window $\\xi$' }, { key: 'zeta', label: 'authority $\\zeta$' }, { key: 'load', label: 'gripper load / limit' },
]);
now.body.append(ro.el);
const colorCard = card('Color of the sheet', '');
const colorSeg = segmented({ options: [
    { value: 'T', label: '$T$', title: 'temperature' }, { value: 'Ts', label: '$\\Ts$', title: 'temperature target' },
    { value: 'err', label: '$\\Ts-T$', title: 'temperature error' }, { value: 'eps', label: '$\\eps$', title: 'strain demand' },
    { value: 'chi', label: '$\\chi$', title: 'degradation or crystallization' }], value: 'T', onChange: (v) => { state.color = v; refresh(true); } });
const colorHelp = h('p', { class: 'control-help' }, '');
const layers = h('div', { class: 'layer-grid' },
    toggle({ label: 'target shape', value: true, onChange: (v) => scene?.setLayer('target', v) }).el,
    toggle({ label: 'heated band', value: true, onChange: (v) => scene?.setLayer('band', v) }).el,
    toggle({ label: 'feature points', value: true, onChange: (v) => scene?.setLayer('features', v) }).el,
    toggle({ label: 'robots', value: true, onChange: (v) => scene?.setLayer('robots', v) }).el);
colorCard.body.append(colorSeg.el, colorHelp, h('div', { class: 'group-label' }, 'Show'), layers);
const resultCard = card('Result of this run', 'Tables II–III');
const resultBody = h('div');
resultCard.body.append(resultBody);
rail.append(now.el, colorCard.el, resultCard.el);

const plotsCard = card('Measured during the run', '');
const followSeg = segmented({ options: [{ value: true, label: 'up to now' }, { value: false, label: 'whole run' }], value: true,
    onChange: (v) => { state.follow = v; drawPlots(); } });
plotsCard.heading.append(followSeg.el);
const plotGrid = h('div', { class: 'plots four' });
plotsCard.body.append(plotGrid);
function plotBox(title, legendItems, opts) {
    const box = h('div', { class: 'plot-box' }, h('div', { class: 'plot-title' }, label(title)));
    const canvas = h('canvas', { class: 'plot-canvas' });
    box.append(canvas, seriesLegend(legendItems));
    plotGrid.append(box);
    return new LinePlot(canvas, opts);
}
const P = palette();
const plots = {
    shape: plotBox('Shape error [mm]', [{ label: 'features $\\norm{\\ve_s}/\\sqrt K$', color: P.shape }, { label: 'all nodes', color: P.muted, dash: 'dashed' },
        { label: 'tolerance', color: P.cbf, dash: 'dotted' }], { xLabel: 'time [s]', logY: true, yMin: 0.03 }),
    temp: plotBox('Temperature of the forming region [°C]', [{ label: 'mean over $\\OFd$', color: P.temperature }, { label: 'setpoint $\\Tc$', color: P.tstar, dash: 'dashed' },
        { label: 'process window', color: '#e9b949', dash: 'band' }], { xLabel: 'time [s]', yIncludeZero: false }),
    load: plotBox('Gripper loads / limits', [{ label: '$\\norm{\\vm_1}/\\mbar$', color: P.gripper1 }, { label: '$\\norm{\\vm_2}/\\mbar$', color: P.gripper2 },
        { label: 'forces $\\norm{\\vf_g}/\\fbar$', color: P.muted, dash: 'dotted' }, { label: 'margin $1-\\eps_h$', color: P.cbf, dash: 'dashed' }], { xLabel: 'time [s]' }),
    heat: plotBox('Heat input and gain schedule', [{ label: 'authority $\\zeta$ (7)', color: P.gate }, { label: 'window fraction $\\xi$ (9)', color: P.readiness },
        { label: 'power / max', color: P.jet, dash: 'dotted' }], { xLabel: 'time [s]', y: [0, 1.05] }),
};
const stage = h('div', { class: 'stage wide-rail' }, h('div', { class: 'stack' }, viewCard.el), rail);
ws.append(top.el, stage, plotsCard.el);

// ------------------------------------------------------------------ scene
let scene = null;
try {
    const cell = await loadCell();
    scene = new CellScene(view, cell);
    scene.refreshTheme();
    onThemeChange(() => { scene.refreshTheme(); refresh(true); drawPlots(); drawTimeline(); });
} catch (err) {
    toast(`The 3D view could not be loaded (${err.message}).`);
}

function baseOf(key) { return key.split('-')[0]; }

function variantsOf(base) {
    return data.runs.filter((r) => r.key === base || r.key.startsWith(`${base}-`)).map((r) => ({ value: r.key, label: r.variant }));
}

async function choose(key) {
    const base = baseOf(key);
    if (!runsByKey[key]) key = base;
    scenarioSeg.set(base);
    variantSel.el.replaceChildren(...variantsOf(base).map((o) => h('option', { value: o.value }, o.label)));
    variantSel.set(key);
    variantSel.el.disabled = variantsOf(base).length < 2;
    state.key = key;
    const token = ++state.token;
    loading.classList.remove('hidden');
    let run;
    try { run = await loadRun(key); } catch (err) { toast(`Could not load ${err.message}.`); return; }
    if (token !== state.token) return;
    loading.classList.add('hidden');
    state.run = run;
    state.t = Math.min(state.t, run.tEnd);
    if (state.t >= run.tEnd - 1e-6) state.t = 0;
    scene?.setRun(run);
    describe(run);
    fillResults();
    refresh(true);
    drawPlots();
    drawTimeline();
    try { history.replaceState(null, '', `?run=${key}`); } catch { /* sandboxed */ }
}

function describe(run) {
    const m = run.meta, info = runsByKey[m.key];
    document.getElementById('runNote').textContent = `${m.title} · ${m.material}, window ${m.T_lo}–${m.T_hi} °C, Tg ${m.T_g} °C`;
    top.note.textContent = info.variant === 'full controller' ? 'full controller' : `ablation: ${info.variant}`;
    const M = info.metrics, full = runsByKey[baseOf(m.key)]?.metrics;
    const row = (name, v, ref, digits, bad) => h('tr', {}, h('td', {}, label(name)),
        h('td', { class: bad ? 'bad-value' : '' }, v === null || v === undefined ? '–' : fmt(v, digits)),
        h('td', { class: 'muted-cell' }, ref === undefined || m.key === baseOf(m.key) ? '' : (ref === null ? '–' : fmt(ref, digits))));
    const reached = M.reached !== false && M.t_form !== null && m.t_reached !== null;
    resultBody.replaceChildren(h('table', { class: 'notation compact' },
        h('thead', {}, h('tr', {}, h('th', {}, ''), h('th', {}, 'this run'), h('th', {}, m.key === baseOf(m.key) ? '' : 'full'))),
        h('tbody', {},
            row('target reached at $t_{\\mathrm F}$ [s]', reached ? m.t_reached : null, full?.t_form, 0),
            row('error after release $e_{\\mathrm{rel}}$ [mm]', M.e_released_mm, full?.e_released_mm, 2, M.e_released_mm > 5),
            row('peak load / limit', M.peak_load, full?.peak_load, 2, M.peak_load > 1),
            row('$\\chi_{\\max}$', M.chi_max, full?.chi_max, 3, M.chi_max > 0.5),
            row('heat [kJ]', M.energy_kJ, full?.energy_kJ, 1))));
}

function fillResults() {
    const body = document.querySelector('#resultsTable tbody');
    if (!body || body.childElementCount) { markRow(); return; }
    const group = (title) => h('tr', { class: 'group' }, h('td', { colspan: 5 }, title));
    body.append(group('Scenarios, full controller (Table II)'));
    for (const r of data.runs.filter((x) => x.group === 'scenario')) body.append(runRow(r, SHORT[r.key]));
    body.append(group('Ablations (Table III)'));
    for (const r of data.runs.filter((x) => x.group === 'ablation')) body.append(runRow(r, `${r.key.startsWith('diagonal') ? 'PLA: ' : ''}${r.variant}`));
    markRow();
}
function runRow(r, name) {
    const M = r.metrics, reached = r.t_reached !== null;
    const tr = h('tr', { 'data-show': r.key, title: 'Replay this run' },
        h('td', {}, label(name.replace('T_f', '$\\Tf$').replace('d_s', '$\\dhat_s$'))), h('td', {}, reached ? fmt(r.t_reached, 0) : '–'),
        h('td', {}, fmt(M.e_released_mm, 2)), h('td', { class: M.peak_load > 1 ? 'bad-value' : '' }, fmt(M.peak_load, 2)),
        h('td', { class: M.chi_max > 0.5 ? 'bad-value' : '' }, fmt(M.chi_max, 3)));
    tr.addEventListener('click', () => { choose(r.key); });
    return tr;
}
function markRow() {
    for (const tr of document.querySelectorAll('#resultsTable tr[data-show]')) tr.classList.toggle('active', tr.dataset.show === state.key);
}

// ------------------------------------------------------------------ drawing
let colorState = null;
function colorFunctions(run) {
    const m = run.meta, n = run.n;
    const buf = (state.colorBuf ||= {});
    const field = (name) => run.field(name, state.t, buf[name] && buf[name].length === n ? buf[name] : (buf[name] = new Float32Array(n)));
    const mat = { T_amb: m.T_amb, T_g: m.T_g, T_lo: m.T_lo, T_f: m.T_f, T_hi: m.T_hi };
    if (state.color === 'T' || state.color === 'Ts') {
        const map = sheetMap(mat), v = field(state.color);
        return { fn: (i) => map.fn(v[i]), map, title: state.color === 'T' ? 'temperature T [°C]' : 'temperature target T* [°C]',
            ticks: [[m.T_amb, `${m.T_amb} °C`], [m.T_g, 'Tg'], [0.5 * (m.T_lo + m.T_hi), 'window']], range: [m.T_lo, m.T_hi],
            help: state.color === 'T' ? 'Temperature measured by the thermal camera.' : 'Temperature target (6): the smoothed setpoint over the cumulative forming region, approached at a bounded rate.' };
    }
    if (state.color === 'err') {
        const map = errorMap(30), T = field('T'), Ts = field('Ts');
        return { fn: (i) => map.fn(Ts[i] - T[i]), map, title: 'temperature error T* − T [°C]', ticks: [[-30, '−30 (overheated)'], [0, '0'], [30, '30 (deficit)']],
            help: 'Error of EHCC: blue regions lack heat (deficit e₊), red regions are above the target.' };
    }
    if (state.color === 'eps') {
        const map = demandMap(0.08), v = field('eps'), on = data.params.demand.eps_on;
        return { fn: (i) => map.fn(v[i]), map, title: 'strain demand ε', ticks: [[0, '0'], [on, 'ε_on'], [0.08, '0.08']],
            help: 'Strain demand (4) between the measured and the target surface; the forming region (5) collects the points above ε_on.' };
    }
    const map = chiMap(), v = field('chi');
    return { fn: (i) => map.fn(v[i]), map, title: m.material === 'PLA' ? 'crystallization χ' : 'degradation χ', ticks: [[0, '0'], [1, '1']],
        help: m.material === 'PLA' ? 'Cold crystallization of PLA above the window (it stiffens the heated material).' : 'Thermal degradation above the process window.' };
}

let lastBar = '';
function refresh(force = false) {
    const run = state.run;
    if (!run) return;
    const m = run.meta;
    colorState = colorFunctions(run);
    const Ts = run.field('Ts', state.t, state.tsBuf && state.tsBuf.length === run.n ? state.tsBuf : (state.tsBuf = new Float32Array(run.n)));
    const s = scene?.update(state.t, colorState.fn, { values: Ts, level: m.T_amb + 0.5 * (m.T_f - m.T_amb) }) || run.state(state.t);
    // colour bar
    const barKey = `${state.color}|${m.key}|${palette().dark}`;
    if (force || barKey !== lastBar) {
        lastBar = barKey;
        document.getElementById('barTitle').textContent = colorState.title;
        drawBar(barCanvas, colorState.map.stops);
        barLabels.replaceChildren(...colorState.ticks.map(([v, text]) => {
            const x = (v - colorState.map.lo) / (colorState.map.hi - colorState.map.lo);
            return h('span', { style: `left:${(100 * Math.min(1, Math.max(0, x))).toFixed(1)}%` }, text);
        }));
        if (colorState.range) {
            const x0 = (colorState.range[0] - colorState.map.lo) / (colorState.map.hi - colorState.map.lo);
            const x1 = (colorState.range[1] - colorState.map.lo) / (colorState.map.hi - colorState.map.lo);
            barLabels.append(h('i', { class: 'colorbar-range', style: `left:${(100 * x0).toFixed(1)}%;width:${(100 * (x1 - x0)).toFixed(1)}%` }));
        }
        colorHelp.textContent = colorState.help;
    }
    // readouts
    const phase = PHASES[s.phase];
    clockEl.textContent = clock(state.t);
    phaseBadge.textContent = PHASE_LABEL[phase];
    phaseBadge.style.background = palette()[`${phase}Strong`];
    ro.set('phase', PHASE_LABEL[phase]);
    ro.set('err', fmt(1e3 * run.logAt('e_feat', state.t), 2));
    const Tc = run.logAt('T_core', state.t);
    ro.set('temp', fmt(Tc, 0), Tc >= m.T_lo && Tc <= m.T_hi ? 'good' : '');
    ro.set('xi', fmt(run.logAt('readiness', state.t), 2));
    ro.set('zeta', fmt(run.logAt('gate', state.t), 2));
    const load = Math.max(run.logAt('m1', state.t) / m.m_max, run.logAt('m2', state.t) / m.m_max, run.logAt('f1', state.t) / m.f_max, run.logAt('f2', state.t) / m.f_max);
    ro.set('load', fmt(load, 2), load > 1 ? 'bad' : '');
    legend3d.replaceChildren(
        h('span', {}, h('i', { style: `background:${palette().target}` }), 'target shape (dashed)'),
        h('span', {}, h('i', { style: 'background:#0f9d8f' }), 'heated band'),
        h('span', {}, h('i', { class: 'dot', style: 'background:#ffffff;border:1px solid #888' }), 'feature points'),
        s.gunOn ? h('span', {}, h('i', { class: 'dot', style: 'background:#ff7a1a' }), 'focal point p') : null);
    markRow();
}

function phaseSpans(run) {
    const p = palette(), out = [];
    PHASES.forEach((ph, k) => {
        const t0 = run.phaseStart[k];
        if (t0 === null) return;
        const next = run.phaseStart.slice(k + 1).find((v) => v !== null);
        out.push({ x0: t0, x1: next ?? run.tEnd, color: alpha(p[`${ph}Strong`], p.dark ? 0.1 : 0.08) });
    });
    return out;
}

let lastPlot = 0;
function drawPlots() {
    const run = state.run;
    if (!run) return;
    lastPlot = performance.now();
    const L = run.log, m = run.meta, p = palette(), t = L.t;
    const upTo = state.follow ? t.findIndex((v) => v > state.t) : -1;
    const cut = (arr) => (upTo < 0 ? arr : arr.slice(0, Math.max(upTo, 1)));
    const xr = state.follow ? [0, Math.min(run.tEnd, Math.max(30, state.t * 1.12))] : [0, run.tEnd];
    const tt = cut(t), spans = phaseSpans(run), cursor = [{ x: state.t, color: alpha(p.ink, 0.55), dash: [] }];
    for (const plot of Object.values(plots)) plot.opts.x = xr;
    plots.shape.set({ series: [
        { x: tt, y: cut(L.e_feat).map((v) => 1e3 * v), color: p.shape, width: 1.8 },
        { x: tt, y: cut(L.e_proc).map((v) => 1e3 * v), color: p.muted, dash: [5, 4], width: 1.2 }],
    hlines: [{ y: 1e3 * m.tol || 3, color: p.cbf, dash: [2, 3] }], spans, vlines: cursor });
    const win = { x: [0, run.tEnd], lo: [m.T_lo, m.T_lo], hi: [m.T_hi, m.T_hi], color: alpha('#f2c14e', p.dark ? 0.28 : 0.42) };
    plots.temp.opts.y = [m.T_amb - 5, m.T_hi + 15];
    plots.temp.set({ series: [
        { x: tt, y: cut(L.T_c).map((v) => (v < 0 ? NaN : v)), color: p.tstar, dash: [5, 4], width: 1.2 },
        { x: tt, y: cut(L.T_core), color: p.temperature, width: 1.8 }],
    fills: [win], hlines: [{ y: m.T_g, color: '#6d28d9', dash: [2, 3], label: 'Tg' }], spans, vlines: cursor });
    plots.load.set({ series: [
        { x: tt, y: cut(L.f1).map((v) => v / m.f_max), color: p.gripper1, dash: [2, 3], width: 1, alpha: 0.8 },
        { x: tt, y: cut(L.f2).map((v) => v / m.f_max), color: p.gripper2, dash: [2, 3], width: 1, alpha: 0.8 },
        { x: tt, y: cut(L.m1).map((v) => v / m.m_max), color: p.gripper1, width: 1.7 },
        { x: tt, y: cut(L.m2).map((v) => v / m.m_max), color: p.gripper2, width: 1.7 }],
    hlines: [{ y: 1, color: p.cbf, dash: [], width: 1.2, label: 'limit', scale: true }, { y: 1 - m.eps_h, color: p.cbf, dash: [5, 4] }], spans, vlines: cursor });
    plots.heat.set({ series: [
        { x: tt, y: cut(L.power).map((v) => v / Math.max(1, m.heater.P * m.heater.eta_max)), color: p.jet, dash: [2, 3], width: 1.1 },
        { x: tt, y: cut(L.gate), color: p.gate, width: 1.7 },
        { x: tt, y: cut(L.readiness), color: p.readiness, width: 1.7 }], spans, vlines: cursor });
}

function drawTimeline() {
    const run = state.run;
    if (!run) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2), w = timeline.clientWidth, hgt = timeline.clientHeight;
    if (!w || !hgt) return;
    timeline.width = Math.round(w * dpr); timeline.height = Math.round(hgt * dpr);
    const ctx = timeline.getContext('2d'), p = palette(), font = getComputedStyle(document.body).fontFamily;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const X = (t) => 4 + (w - 8) * t / run.tEnd, y0 = 4, bh = hgt - 12;
    PHASES.forEach((ph, k) => {
        const t0 = run.phaseStart[k];
        if (t0 === null) return;
        const next = run.phaseStart.slice(k + 1).find((v) => v !== null) ?? run.tEnd;
        ctx.fillStyle = p[ph];
        ctx.fillRect(X(t0), y0, X(next) - X(t0), bh);
        ctx.fillStyle = p[`${ph}Strong`];
        ctx.fillRect(X(t0), y0 + bh - 3, X(next) - X(t0), 3);
        if (X(next) - X(t0) > 48) {
            ctx.font = `700 10px ${font}`; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
            ctx.fillText(PHASE_LABEL[ph].toUpperCase(), X(t0) + 6, y0 + bh / 2 - 1);
        }
    });
    ctx.fillStyle = p.ink;
    const x = X(state.t);
    ctx.fillRect(x - 1, 1, 2, hgt - 4);
    ctx.beginPath(); ctx.arc(x, hgt - 4, 4, 0, 2 * Math.PI); ctx.fill();
}

function seek(t) {
    if (!state.run) return;
    state.t = Math.max(0, Math.min(state.run.tEnd, t));
    refresh();
    drawPlots();
    drawTimeline();
}
let dragging = false;
const seekFromEvent = (e) => {
    const r = timeline.getBoundingClientRect();
    seek(state.run.tEnd * (e.clientX - r.left - 4) / Math.max(1, r.width - 8));
};
timeline.addEventListener('pointerdown', (e) => { dragging = true; timeline.setPointerCapture(e.pointerId); seekFromEvent(e); });
timeline.addEventListener('pointermove', (e) => { if (dragging) seekFromEvent(e); });
timeline.addEventListener('pointerup', () => { dragging = false; });
new ResizeObserver(() => { drawTimeline(); refresh(true); }).observe(timeline);

// ------------------------------------------------------------------ playback
let last = null;
function togglePlay() {
    state.playing = !state.playing;
    if (state.playing && state.run && state.t >= state.run.tEnd - 1e-6) state.t = 0;
    playButton.replaceChildren(label(state.playing ? '❚❚ Pause' : '▶ Play'));
    last = null;
    if (state.playing) requestAnimationFrame(tick);
}
function tick(now) {
    if (!state.playing) return;
    const run = state.run;
    if (run) {
        const dt = last === null ? 0 : Math.min(0.1, (now - last) / 1000);
        const speed = state.speed === 'auto' ? AUTO[run.phaseAt(state.t)] : state.speed;
        state.t = Math.min(run.tEnd, state.t + speed * dt);
        refresh();
        drawTimeline();
        if (now - lastPlot > 120) drawPlots();
        if (state.t >= run.tEnd) togglePlay();
    }
    last = now;
    requestAnimationFrame(tick);
}

await choose(state.key);
