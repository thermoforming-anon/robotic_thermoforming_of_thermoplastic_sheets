// Page 2, method: the laws of Sec. IV running on a strip seen from the side (js/sim/strip.js).
import { css, sheetMap } from '../lib/colormap.js';
import { LinePlot } from '../lib/plot.js';
import { initPage, loadData } from '../lib/shell.js';
import { alpha, onThemeChange, palette } from '../lib/theme.js';
import { button, card, clock, fmt, h, label, readouts, segmented, seriesLegend, slider, toggle } from '../lib/ui.js';
import { PHASES, SHEETS, StripSim, TARGETS } from '../sim/strip.js';

await initPage();
const data = await loadData();
const PHASE_LABEL = { form: 'Form', hold: 'Hold', cool: 'Cool', released: 'Released' };

const settings = { material: 'PETG', target: 'fold', heat: 'ehcc', cbf: true, prior: 'thermal', schedule: true, cooling: 'ramp', mbarShare: 0.3 };
let sim = null, playing = false, speed = 8, last = null;

// ------------------------------------------------------------------ layout
const ws = document.getElementById('workspace');
const top = card('Strip', '');
const runButton = button('▶ Run', () => togglePlay(), { primary: true });
const clockEl = h('span', { class: 'clock' }, '0:00');
const speedSeg = segmented({ options: [{ value: 1, label: '1×' }, { value: 4, label: '4×' }, { value: 8, label: '8×' }, { value: 32, label: '32×' }],
    value: 8, onChange: (v) => { speed = v; } });
const materialSeg = segmented({ options: Object.keys(SHEETS).map((k) => ({ value: k, label: k })), value: 'PETG',
    onChange: (v) => { settings.material = v; restart(); } });
const targetSeg = segmented({ options: Object.entries(TARGETS).map(([k, t]) => ({ value: k, label: t.label })), value: 'fold',
    onChange: (v) => { settings.target = v; restart(); } });
const note = h('span', { class: 'hint' }, '');
top.body.append(
    h('div', { class: 'toolbar' }, runButton, button('↺ Restart', () => restart()), button('⏭ Skip 30 s', () => skip(30)),
        h('span', { class: 'toolbar-divider' }), speedSeg.el, clockEl),
    h('div', { class: 'toolbar' }, h('span', { class: 'hint' }, 'material'), materialSeg.el, h('span', { class: 'hint' }, 'target'), targetSeg.el),
    h('div', { class: 'toolbar' }, note));

const viewCard = card('Side view', 'heat gun not to scale');
const side = h('canvas', { class: 'side-view' });
viewCard.body.append(side, h('div', { class: 'legend' },
    legendItem('target shape (dashed)', palette().target, 'dashed'), legendItem('strain demand ε', palette().demand, 'band'),
    legendItem('forming region Ω_F', '#0f9d8f', 'line'), legendItem('cumulative Ω_FD', '#0f9d8f', 'dotted'),
    legendItem('flat strip at t = 0', palette().muted, 'dotted')));
const profiles = h('div', { class: 'plots' });
function plotBox(parent, title, legendItems, opts, cls = 'plot-canvas') {
    const box = h('div', { class: 'plot-box' }, h('div', { class: 'plot-title' }, label(title)));
    const canvas = h('canvas', { class: cls });
    box.append(canvas, seriesLegend(legendItems));
    parent.append(box);
    return new LinePlot(canvas, opts);
}
const P = palette();
const profT = plotBox(profiles, 'Temperature along the strip [°C]', [{ label: '$T$', color: P.temperature }, { label: 'target $\\Ts$', color: P.tstar, dash: 'dashed' },
    { label: 'process window', color: '#e9b949', dash: 'band' }, { label: 'heat-gun focal point $\\vp$', color: P.focal, dash: 'dotted' }],
{ xLabel: 'position along the strip [mm]', yIncludeZero: false }, 'plot-canvas short');
const profE = plotBox(profiles, 'Strain demand along the strip', [{ label: '$\\eps$ (4)', color: P.demand }, { label: '$\\eps_{\\mathrm{on}}$, $\\eps_{\\mathrm{off}}$', color: P.demand, dash: 'dashed' },
    { label: 'forming region $\\OF$', color: '#0f9d8f', dash: 'band' }], { xLabel: 'position along the strip [mm]' }, 'plot-canvas short');
viewCard.body.append(profiles);

const rail = h('div', { class: 'rail' });
const now = card('Now', '');
const ro = readouts([
    { key: 'phase', label: 'phase' }, { key: 'err', label: 'feature error [mm]' }, { key: 'load', label: 'moment $|M|/\\mbar$' },
    { key: 'xi', label: 'window fraction $\\xi$' }, { key: 'lam', label: 'gain $\\lambda$ [1/s]' }, { key: 'zeta', label: 'authority $\\zeta$' },
]);
const status = h('div', { class: 'status-row' });
now.body.append(ro.el, h('div', { style: 'margin-top:10px' }, status));
const ctrl = card('Controller', 'changes apply at once');
const heatSeg = segmented({ options: [{ value: 'ehcc', label: 'EHCC' }, { value: 'off', label: 'none' }, { value: 'open_loop', label: 'open loop' },
    { value: 'uniform', label: 'whole strip' }], value: 'ehcc', onChange: (v) => set('heat', v) });
const coolSeg = segmented({ options: [{ value: 'ramp', label: 'ramp' }, { value: 'hold', label: 'transition hold' }, { value: 'natural', label: 'natural' }],
    value: 'ramp', onChange: (v) => set('cooling', v) });
const limit = slider({ label: 'moment limit $\\mbar$', description: 'share of the moment that bends the cold strip to the target', min: 0.15, max: 1.2, step: 0.05,
    value: 0.3, format: (v) => `${Math.round(100 * v)} %`, onChange: (v) => { settings.mbarShare = v; if (sim) sim.sheet.mbar = Math.round(v * sim.Mcold * 100) / 100; refreshLimit(); } });
const limitOut = h('p', { class: 'control-help' }, '');
ctrl.body.append(
    h('div', { class: 'group-label' }, 'Heating'), heatSeg.el,
    h('div', { class: 'group-label' }, 'Shape control'),
    toggle({ label: 'barriers and QP (11)–(13)', value: true, onChange: (v) => set('cbf', v) }).el,
    toggle({ label: 'temperature-dependent prior $\\mJ_0(t)$', value: true, onChange: (v) => set('prior', v ? 'thermal' : 'cold') }).el,
    toggle({ label: 'gain scheduling (9)', value: true, onChange: (v) => set('schedule', v) }).el,
    limit.el, limitOut,
    h('div', { class: 'group-label' }, 'Cooling schedule'), coolSeg.el);
rail.append(now.el, ctrl.el);

const plotsCard = card('Over time', '');
const grid = h('div', { class: 'plots four' });
plotsCard.body.append(grid);
const plots = {
    shape: plotBox(grid, 'Feature error [mm]', [{ label: '$\\norm{\\ve_s}/\\sqrt K$', color: P.shape }, { label: 'tolerance', color: P.cbf, dash: 'dotted' }],
        { xLabel: 'time [s]', logY: true, yMin: 0.05 }),
    temp: plotBox(grid, 'Temperature of $\\OFd$ [°C]', [{ label: 'mean', color: P.temperature }, { label: 'setpoint $\\Tc$', color: P.tstar, dash: 'dashed' },
        { label: 'window', color: '#e9b949', dash: 'band' }], { xLabel: 'time [s]', yIncludeZero: false }),
    load: plotBox(grid, 'Gripper moment $|M|/\\mbar$', [{ label: 'moment', color: P.gripper2 }, { label: 'margin $1-\\eps_h$', color: P.cbf, dash: 'dashed' },
        { label: 'barrier active', color: P.cbf, dash: 'band' }], { xLabel: 'time [s]' }),
    jac: plotBox(grid, 'Moment Jacobian $J_w$ [N m s/m]', [{ label: 'true', color: P.truth }, { label: 'prior $J_0$', color: P.prior, dash: 'dashed' },
        { label: 'estimate $\\hat J$', color: P.estimate }], { xLabel: 'time [s]', logY: true }),
};
const stage = h('div', { class: 'stage wide-rail' }, h('div', { class: 'stack' }, viewCard.el), rail);
ws.append(top.el, stage, plotsCard.el);

function legendItem(text, color, kind) {
    const item = h('span', { class: 'legend-item' }, h('i', { class: `swatch ${kind === 'line' ? '' : kind}` }), label(text.replace('Ω_F', '$\\OF$').replace('Ω_FD', '$\\OFd$').replace('ε', '$\\eps$')));
    item.firstChild.style.color = color;
    return item;
}

// ------------------------------------------------------------------ simulation
function set(key, value) {
    settings[key] = value;
    if (sim) sim.o[key] = value;
}

function restart() {
    sim = new StripSim(data, { ...settings, mbar: null });
    sim.sheet.mbar = Math.round(settings.mbarShare * sim.Mcold * 100) / 100;
    refreshLimit();
    const m = sim.m;
    let maxDemand = 0;
    for (const e of sim.free) maxDemand = Math.max(maxDemand, 0.5 * sim.sheet.h * Math.abs(sim.kstar[e]));
    const sh = sim.sheet;
    note.replaceChildren(label(`${m.label}: ${Math.round(sh.L * 1e3)} × ${Math.round(sh.b * 1e3)} × ${sh.h * 1e3} mm, window ${m.window[0]}–${m.window[1]} °C, $\\Tg$ = ${m.T_g} °C, heat gun ${sh.P} W.`
        + (maxDemand < data.params.demand.eps_on ? ` The target needs at most ${(100 * maxDemand).toFixed(1)} % strain, below $\\eps_{\\mathrm{on}}$: rule (5) selects no region to heat, and the strip springs back after release.` : '')));
    draw();
}

function refreshLimit() {
    if (!sim) return;
    limitOut.textContent = `m̄ = ${sim.sheet.mbar.toFixed(2)} N m (bending the cold strip to the target takes ${sim.Mcold.toFixed(2)} N m)`;
}

function skip(seconds) {
    if (!sim) return;
    const end = sim.t + seconds;
    while (!sim.done && sim.t < end) sim.step();
    draw();
}

function togglePlay() {
    if (sim?.done) restart();
    playing = !playing;
    runButton.replaceChildren(label(playing ? '❚❚ Pause' : '▶ Run'));
    last = null;
    if (playing) requestAnimationFrame(tick);
}

let lastPlots = 0;
function tick(now) {
    if (!playing) return;
    const dt = last === null ? 0 : Math.min(0.1, (now - last) / 1000);
    last = now;
    let steps = Math.round(speed * dt / sim.o.dt + (tick.rest || 0));
    tick.rest = speed * dt / sim.o.dt - Math.round(speed * dt / sim.o.dt);
    steps = Math.min(steps, 400);
    for (let k = 0; k < steps && !sim.done; k++) sim.step();
    drawScene();
    if (now - lastPlots > 150) { drawPlots(); lastPlots = now; }
    if (sim.done) { togglePlay(); drawPlots(); return; }
    requestAnimationFrame(tick);
}

// ------------------------------------------------------------------ drawing
function draw() { drawScene(); drawPlots(); }

function sideFrame(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2), w = canvas.clientWidth, hgt = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(hgt * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(hgt * dpr); }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, hgt);
    return { ctx, w, hgt };
}

function drawScene() {
    if (!sim) return;
    const { ctx, w, hgt } = sideFrame(side);
    if (!w || !hgt) return;
    const p = palette(), font = getComputedStyle(document.body).fontFamily, sh = sim.sheet, N = sim.N;
    const cur = sim.shape(sim.kappa), tgt = sim.shape(sim.kstar);
    // view: rotated by -Theta/2 about the middle of the strip (a symmetric V for a centred fold), in the frame of gripper 1
    const mid = Math.round(N / 2), rot = -0.5 * sim.Theta;
    const c = Math.cos(rot), s = Math.sin(rot), ox = cur.x[mid], oz = cur.z[mid];
    const scale = Math.min(w / (sh.L * 1.3), hgt / 0.33);
    const X = (x, z) => w / 2 + scale * (c * (x - ox) - s * (z - oz));
    const Y = (x, z) => hgt * 0.6 - scale * (s * (x - ox) + c * (z - oz));
    const thick = Math.max(4, scale * sh.h * 1.6);
    // flat strip at t = 0 (dotted), aligned at gripper 1
    const flat = sim.shape(new Float64Array(N));
    polyline(ctx, flat, X, Y, alpha(p.muted, 0.7), 1.4, [2, 4]);
    // target (dashed), drawn behind the strip
    polyline(ctx, tgt, X, Y, p.target, 2.2, [7, 5]);
    // strain demand: ribbon below the strip (the side away from the gun), width proportional to eps
    const eps = sim.eps || new Float64Array(N);
    ctx.fillStyle = alpha(p.demand, 0.5);
    for (let e = 0; e < N; e++) {
        const v = Math.min(1, eps[e] / 0.08);
        if (v < 0.02) continue;
        const nx = -(cur.z[e + 1] - cur.z[e]), nz = cur.x[e + 1] - cur.x[e], L = Math.hypot(nx, nz) || 1;
        const off = (thick / 2 + 2) / scale, wid = (2 + 26 * v) / scale;
        const q = [[cur.x[e] - nx / L * off, cur.z[e] - nz / L * off], [cur.x[e + 1] - nx / L * off, cur.z[e + 1] - nz / L * off]];
        ctx.beginPath();
        ctx.moveTo(X(...q[0]), Y(...q[0])); ctx.lineTo(X(...q[1]), Y(...q[1]));
        ctx.lineTo(X(q[1][0] - nx / L * wid, q[1][1] - nz / L * wid), Y(q[1][0] - nx / L * wid, q[1][1] - nz / L * wid));
        ctx.lineTo(X(q[0][0] - nx / L * wid, q[0][1] - nz / L * wid), Y(q[0][0] - nx / L * wid, q[0][1] - nz / L * wid));
        ctx.closePath(); ctx.fill();
    }
    // the strip, colored by temperature
    const map = sheetMap({ T_amb: sim.T_amb, T_g: sim.T_g, T_lo: sim.T_lo, T_f: sim.T_f, T_hi: sim.T_hi });
    ctx.lineCap = 'butt';
    ctx.strokeStyle = p.dark ? '#0b0d10' : '#4b5563'; ctx.lineWidth = thick + 2;
    pathOf(ctx, cur, X, Y); ctx.stroke();
    for (let e = 0; e < N; e++) {
        ctx.strokeStyle = sim.chi[e] > 0.3 ? css(mixRgb(map.fn(sim.T[e]), [0.29, 0.15, 0.07], Math.min(1, sim.chi[e]))) : css(map.fn(sim.T[e]));
        ctx.lineWidth = thick;
        ctx.beginPath(); ctx.moveTo(X(cur.x[e], cur.z[e]), Y(cur.x[e], cur.z[e])); ctx.lineTo(X(cur.x[e + 1], cur.z[e + 1]), Y(cur.x[e + 1], cur.z[e + 1])); ctx.stroke();
    }
    // forming region (solid) and cumulative forming region (dotted), above the strip
    for (const [mask, dash] of [[sim.formed, [2, 3]], [sim.forming, []]]) {
        ctx.strokeStyle = '#0f9d8f'; ctx.lineWidth = dash.length ? 2 : 3.2; ctx.setLineDash(dash);
        for (let e = 0; e < N; e++) {
            if (!mask[e]) continue;
            const nx = -(cur.z[e + 1] - cur.z[e]), nz = cur.x[e + 1] - cur.x[e], L = Math.hypot(nx, nz) || 1, off = (thick / 2 + (dash.length ? 9 : 4)) / scale;
            ctx.beginPath();
            ctx.moveTo(X(cur.x[e] + nx / L * off, cur.z[e] + nz / L * off), Y(cur.x[e] + nx / L * off, cur.z[e] + nz / L * off));
            ctx.lineTo(X(cur.x[e + 1] + nx / L * off, cur.z[e + 1] + nz / L * off), Y(cur.x[e + 1] + nx / L * off, cur.z[e + 1] + nz / L * off));
            ctx.stroke();
        }
    }
    ctx.setLineDash([]);
    // grippers: clamps on the grasped ends, the moment as an arc at gripper 2
    const g = Math.round(sh.grasp / sim.ds);
    const load = Math.abs(sim.M) / sh.mbar, loadColor = load > 1 ? p.bad : load > 1 - data.params.barrier.eps - 0.02 ? p.warn : p.gripper2;
    for (const [i0, i1, name, color] of [[0, g, 'gripper 1', p.gripper1], [N - g, N, 'gripper 2', p.gripper2]]) {
        const ax = X(cur.x[i0], cur.z[i0]), ay = Y(cur.x[i0], cur.z[i0]), bx = X(cur.x[i1], cur.z[i1]), by = Y(cur.x[i1], cur.z[i1]);
        const ang = Math.atan2(by - ay, bx - ax), len = Math.hypot(bx - ax, by - ay);
        ctx.save(); ctx.translate((ax + bx) / 2, (ay + by) / 2); ctx.rotate(ang);
        ctx.fillStyle = p.dark ? '#5b636e' : '#2f343a';
        roundRect(ctx, -len / 2 - 4, -thick / 2 - 11, len + 8, 9, 3); ctx.fill();
        roundRect(ctx, -len / 2 - 4, thick / 2 + 2, len + 8, 9, 3); ctx.fill();
        ctx.fillStyle = color; ctx.fillRect(-len / 2 - 4, -thick / 2 - 11, 4, thick + 22);
        ctx.restore();
        ctx.fillStyle = p.ink; ctx.font = `600 11px ${font}`; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
        const ny = Math.max(ay, by) + thick + 16;
        ctx.fillText(name, (ax + bx) / 2, Math.min(hgt - 14, ny));
    }
    if (!sim.released && Math.abs(sim.M) > 1e-4) {
        const ex = X(cur.x[N - g], cur.z[N - g]), ey = Y(cur.x[N - g], cur.z[N - g]), r = 26 + 10 * Math.min(load, 1.5);
        const dir = Math.sign(sim.M) * -1;
        ctx.strokeStyle = loadColor; ctx.lineWidth = 2.6;
        const a0 = -Math.PI * 0.75, a1 = a0 + dir * Math.PI * 0.9 * Math.min(1, 0.25 + load);
        ctx.beginPath(); ctx.arc(ex, ey, r, a0, a1, dir < 0); ctx.stroke();
        const hx = ex + r * Math.cos(a1), hy = ey + r * Math.sin(a1), t = a1 + dir * Math.PI / 2;
        ctx.fillStyle = loadColor; ctx.beginPath();
        ctx.moveTo(hx + 7 * Math.cos(t), hy + 7 * Math.sin(t));
        ctx.lineTo(hx + 5 * Math.cos(t + 2.3), hy + 5 * Math.sin(t + 2.3)); ctx.lineTo(hx + 5 * Math.cos(t - 2.3), hy + 5 * Math.sin(t - 2.3)); ctx.fill();
        ctx.font = `700 11px ${font}`; ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
        ctx.fillText(`|M| = ${Math.abs(sim.M).toFixed(2)} N m`, ex - 30, ey - r - 4);
        ctx.font = `500 10px ${font}`; ctx.fillStyle = p.muted;
        ctx.fillText(`limit ${sh.mbar.toFixed(2)}${sim.active ? ' · barrier active' : ''}${sim.relaxed ? ' · relaxed' : ''}`, ex - 30, ey - r - 18);
    }
    // heat gun above the focal point, along the normal, at the nozzle distance d (to scale)
    if (sim.gunOn) {
        const e = Math.min(N - 1, Math.max(0, Math.floor(sim.focal / sim.ds)));
        const fx = 0.5 * (cur.x[e] + cur.x[e + 1]), fz = 0.5 * (cur.z[e] + cur.z[e + 1]);
        let nx = -(cur.z[e + 1] - cur.z[e]), nz = cur.x[e + 1] - cur.x[e];
        const L = Math.hypot(nx, nz) || 1; nx /= L; nz /= L;
        // the gun is above the strip: use the normal that points up in the view
        if (Y(fx + nx * 0.01, fz + nz * 0.01) > Y(fx, fz)) { nx = -nx; nz = -nz; }
        // in the view, the jet axis stays within the largest tilt of the paper (15 deg) from the vertical
        {
            const vx = c * nx - s * nz, vz = s * nx + c * nz;            // the normal in view coordinates
            const tilt = Math.max(-0.26, Math.min(0.26, Math.atan2(vx, vz)));
            const ux = Math.sin(tilt), uz = Math.cos(tilt);
            nx = c * ux + s * uz; nz = -s * ux + c * uz;                  // back to the frame of gripper 1
        }
        const H = sim.heater, r = Math.min(1, Math.max(0, (sim.d - H.d_min) / (H.d_max - H.d_min)));
        const sigma = H.sigma_min + (H.sigma_max - H.sigma_min) * r, share = 1 - r;
        const shown = 0.25 * sim.d + 0.015, tipx = fx + nx * shown, tipz = fz + nz * shown;     // nozzle distance compressed
        const tx = -nz, tz = nx;
        ctx.fillStyle = alpha(p.jet, Math.min(0.6, 0.12 + 0.45 * share));
        ctx.beginPath();
        ctx.moveTo(X(tipx, tipz), Y(tipx, tipz));
        ctx.lineTo(X(fx + tx * 1.6 * sigma, fz + tz * 1.6 * sigma), Y(fx + tx * 1.6 * sigma, fz + tz * 1.6 * sigma));
        ctx.lineTo(X(fx - tx * 1.6 * sigma, fz - tz * 1.6 * sigma), Y(fx - tx * 1.6 * sigma, fz - tz * 1.6 * sigma));
        ctx.closePath(); ctx.fill();
        // nozzle and body
        const seg = (a, b, wpx, color) => {
            ctx.strokeStyle = color; ctx.lineWidth = wpx; ctx.lineCap = 'butt';
            ctx.beginPath(); ctx.moveTo(X(tipx + nx * a, tipz + nz * a), Y(tipx + nx * a, tipz + nz * a));
            ctx.lineTo(X(tipx + nx * b, tipz + nz * b), Y(tipx + nx * b, tipz + nz * b)); ctx.stroke();
        };
        seg(0, 0.022, Math.max(3, scale * 0.016), '#9aa3ab');
        seg(0.022, 0.06, Math.max(4, scale * 0.026), '#9aa3ab');
        seg(0.06, 0.13, Math.max(6, scale * 0.034), '#c4482f');
        ctx.fillStyle = p.focal; ctx.beginPath(); ctx.arc(X(fx, fz), Y(fx, fz), 3.5, 0, 2 * Math.PI); ctx.fill();
        ctx.fillStyle = p.ink; ctx.font = `600 11px ${font}`; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
        const lx = X(tipx + nx * 0.08, tipz + nz * 0.08) + Math.max(10, scale * 0.04), ly = Y(tipx + nx * 0.08, tipz + nz * 0.08);
        const text = `heat gun · d = ${(1e3 * sim.d).toFixed(0)} mm · ${sim.power.toFixed(0)} W absorbed`;
        ctx.fillText(text, Math.min(lx, w - ctx.measureText(text).width - 10), Math.max(12, ly));
    }
    // phase badge and time
    const phase = sim.phase;
    ctx.font = `800 10.5px ${font}`; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    const badge = PHASE_LABEL[phase].toUpperCase(), tw = ctx.measureText(badge).width + 18;
    ctx.fillStyle = p[`${phase}Strong`]; roundRect(ctx, 10, 10, tw, 20, 10); ctx.fill();
    ctx.fillStyle = "#ffffff"; ctx.fillText(badge, 19, 20.5);
    ctx.fillStyle = p.muted; ctx.font = `500 11px ${font}`;
    ctx.fillText(`t = ${sim.t.toFixed(1)} s`, 18 + tw, 20.5);
    if (sim.released) {
        ctx.fillStyle = p.ink; ctx.font = `700 12px ${font}`; ctx.textAlign = 'right';
        ctx.fillText(`released: error after release e_rel = ${(1e3 * sim.eRel).toFixed(2)} mm`, w - 14, 20.5);
    }
    // readouts
    clockEl.textContent = clock(sim.t);
    ro.set('phase', PHASE_LABEL[phase]);
    ro.set('err', fmt(1e3 * (sim.released ? sim.eRel : sim.eFeat ?? NaN), 1));
    ro.set('load', fmt(load, 2), load > 1 ? 'bad' : '');
    ro.set('xi', fmt(sim.xi, 2));
    ro.set('lam', fmt(sim.lam, 3));
    ro.set('zeta', fmt(sim.zeta, 2));
    status.replaceChildren(...[
        h('span', { class: `status-chip ${sim.active ? 'on' : ''}` }, sim.active ? 'barrier active' : 'barrier inactive'),
        sim.relaxed ? h('span', { class: 'status-chip bad' }, 'QP relaxed') : null,
        h('span', { class: `status-chip ${sim.gunOn ? 'on' : ''}` }, sim.gunOn ? 'heat gun on' : 'heat gun off'),
        sim.tReached !== null ? h('span', { class: 'status-chip good' }, `target reached at ${sim.tReached.toFixed(0)} s`) : null,
        Math.max(...sim.chi) > 0.3 ? h('span', { class: 'status-chip bad' }, `degraded χ = ${Math.max(...sim.chi).toFixed(2)}`) : null].filter(Boolean));
    drawProfiles(cur);
}

function drawProfiles() {
    const s = Array.from(sim.s, (v) => 1e3 * v), p = palette(), N = sim.N;
    const win = { x: [0, 1e3 * sim.sheet.L], lo: [sim.T_lo, sim.T_lo], hi: [sim.T_hi, sim.T_hi], color: alpha('#f2c14e', p.dark ? 0.28 : 0.42) };
    profT.opts.x = [0, 1e3 * sim.sheet.L];
    profT.opts.y = [sim.T_amb - 5, Math.max(sim.T_hi + 15, Math.min(400, Math.max(...sim.T) + 5))];
    const grasp = 1e3 * sim.sheet.grasp, L = 1e3 * sim.sheet.L;
    const spans = [{ x0: 0, x1: grasp, color: alpha(p.muted, 0.14) }, { x0: L - grasp, x1: L, color: alpha(p.muted, 0.14) }];
    profT.set({ series: [{ x: s, y: Array.from(sim.Ts), color: p.tstar, dash: [5, 4], width: 1.3 }, { x: s, y: Array.from(sim.T), color: p.temperature, width: 1.8 }],
        fills: [win], hlines: [{ y: sim.T_g, color: '#6d28d9', dash: [2, 3], label: 'Tg' }],
        vlines: sim.gunOn ? [{ x: 1e3 * sim.focal, color: p.focal, dash: [2, 3], width: 1.5 }] : [], spans });
    const eps = Array.from(sim.eps || new Float64Array(N)), dm = data.params.demand;
    const formSpans = [...spans];
    for (let e = 0; e < N; e++) if (sim.forming[e]) formSpans.push({ x0: s[e] - 0.5e3 * sim.ds, x1: s[e] + 0.5e3 * sim.ds, color: alpha('#0f9d8f', 0.22) });
    profE.opts.x = [0, L];
    profE.opts.y = [0, Math.max(0.1, ...eps) * 1.05];
    profE.set({ series: [{ x: s, y: eps, color: p.demand, width: 1.8 }],
        hlines: [{ y: dm.eps_on, color: p.demand, dash: [5, 4], label: 'ε_on' }, { y: dm.eps_off, color: p.demand, dash: [2, 3], label: 'ε_off' }], spans: formSpans });
}

function phaseSpans(L) {
    const p = palette(), out = [];
    let start = 0;
    for (let i = 1; i <= L.t.length; i++) {
        if (i === L.t.length || L.phase[i] !== L.phase[start]) {
            const ph = PHASES[L.phase[start]];
            out.push({ x0: L.t[start], x1: L.t[Math.min(i, L.t.length - 1)], color: alpha(p[`${ph}Strong`], p.dark ? 0.1 : 0.08) });
            start = i;
        }
    }
    return out;
}

function decimate(L, keys, max = 1500) {
    const n = L.t.length, step = Math.max(1, Math.ceil(n / max)), out = {};
    for (const k of keys) out[k] = L[k].filter((_, i) => i % step === 0 || i === n - 1);
    return out;
}

function drawPlots() {
    if (!sim) return;
    const L = sim.log, p = palette();
    if (!L.t.length) { for (const plot of Object.values(plots)) plot.set({ series: [], spans: [], fills: [], hlines: [] }); return; }
    const D = decimate(L, ['t', 'e_feat', 'T_core', 'T_c', 'load', 'Jw', 'Jw_hat', 'Jw0', 'active']);
    const spans = phaseSpans(L), x = [0, Math.max(30, L.t[L.t.length - 1])];
    for (const plot of Object.values(plots)) plot.opts.x = x;
    plots.shape.set({ series: [{ x: D.t, y: D.e_feat.map((v) => 1e3 * v), color: p.shape, width: 1.7 }], hlines: [{ y: 3, color: p.cbf, dash: [2, 3] }], spans });
    plots.temp.opts.y = [sim.T_amb - 5, sim.T_hi + 15];
    plots.temp.set({ series: [{ x: D.t, y: D.T_c, color: p.tstar, dash: [5, 4], width: 1.2 }, { x: D.t, y: D.T_core, color: p.temperature, width: 1.7 }],
        fills: [{ x: x, lo: [sim.T_lo, sim.T_lo], hi: [sim.T_hi, sim.T_hi], color: alpha('#f2c14e', p.dark ? 0.28 : 0.42) }],
        hlines: [{ y: sim.T_g, color: '#6d28d9', dash: [2, 3], label: 'Tg' }], spans });
    const active = [];
    for (let i = 0; i < D.t.length - 1; i++) if (D.active[i] === 1) active.push({ x0: D.t[i], x1: D.t[i + 1], color: alpha(p.cbf, 0.18) });
    plots.load.opts.y = [0, Math.max(1.1, ...D.load) * 1.02];
    plots.load.set({ series: [{ x: D.t, y: D.load, color: p.gripper2, width: 1.7 }],
        hlines: [{ y: 1, color: p.cbf, dash: [], width: 1.2, label: 'limit' }, { y: 1 - data.params.barrier.eps, color: p.cbf, dash: [5, 4] }], spans: [...spans, ...active] });
    plots.jac.set({ series: [{ x: D.t, y: D.Jw, color: p.truth, width: 1.5 }, { x: D.t, y: D.Jw0, color: p.prior, dash: [5, 4], width: 1.3 },
        { x: D.t, y: D.Jw_hat, color: p.estimate, width: 1.7 }], spans });
}

// ------------------------------------------------------------------ helpers
function pathOf(ctx, shape, X, Y) {
    ctx.beginPath();
    for (let i = 0; i < shape.x.length; i++) {
        const px = X(shape.x[i], shape.z[i]), py = Y(shape.x[i], shape.z[i]);
        if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py);
    }
}
function polyline(ctx, shape, X, Y, color, width, dash) {
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash); ctx.lineCap = 'round';
    pathOf(ctx, shape, X, Y); ctx.stroke(); ctx.setLineDash([]);
}
function roundRect(ctx, x, y, w, hh, r) {
    ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + hh, r); ctx.arcTo(x + w, y + hh, x, y + hh, r);
    ctx.arcTo(x, y + hh, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}
function mixRgb(a, b, t) { return a.map((v, i) => v + (b[i] - v) * t); }

new ResizeObserver(() => drawScene()).observe(side);
onThemeChange(() => draw());
const initial = new URLSearchParams(location.search);
if (initial.get('material') && SHEETS[initial.get('material')]) { settings.material = initial.get('material'); materialSeg.set(settings.material); }
restart();
if (initial.get('t')) skip(Number(initial.get('t')) || 0);
