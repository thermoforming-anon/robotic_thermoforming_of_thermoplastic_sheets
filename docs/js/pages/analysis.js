// Page 3, analysis: the comparison bound (14) for each row of Theorem 1, condition (15), and the CBF-QP as a
// projection in the metric H. The sketches integrate scalar models that satisfy the hypotheses of each row, with
// random disturbances within their bounds; they illustrate the statements, not the simulated sheet.
import { LinePlot } from '../lib/plot.js';
import { renderMath } from '../lib/math.js';
import { initPage } from '../lib/shell.js';
import { alpha, onThemeChange, palette } from '../lib/theme.js';
import { button, card, fmt, h, label, seriesLegend, slider } from '../lib/ui.js';

await initPage();

let seed = 7;
const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
// piecewise-constant disturbance in [lo, hi], changing every `hold` seconds
function disturbance(lo, hi, hold, T, dt) {
    const out = [];
    let v = lo + (hi - lo) * rand();
    for (let t = 0, k = 0; t <= T + 1e-9; t += dt, k++) {
        if (k % Math.max(1, Math.round(hold / dt)) === 0) v = lo + (hi - lo) * rand();
        out.push(v);
    }
    return out;
}

const ws = document.getElementById('workspace');

// ------------------------------------------------------------------ Theorem 1
const thm = card('Theorem 1: one comparison bound, three quantities', 'scalar models within the hypotheses of each row');
const tabs = h('div', { class: 'steps', role: 'tablist' });
const panels = h('div');
thm.body.append(tabs, panels);
const P = palette();
const rows = [];
function row(key, index, title, build) {
    const tab = h('button', { class: 'step-tab', type: 'button', role: 'tab', 'aria-selected': 'false' }, h('b', {}, index), h('span', {}, title));
    const panel = h('div', { class: 'step-panel', hidden: true });
    tabs.append(tab); panels.append(panel);
    const api = build(panel);
    tab.addEventListener('click', () => select(key));
    rows.push({ key, tab, panel, api });
}
function select(key) {
    for (const r of rows) {
        const on = r.key === key;
        r.tab.setAttribute('aria-selected', String(on));
        r.panel.hidden = !on;
        if (on) r.api.draw();
    }
}
function layout(panel, statement, controls, legendItems) {
    const canvas = h('canvas', { class: 'plot-canvas tall' });
    const status = h('div', { class: 'status-row' });
    const ctrl = h('div', { class: 'analysis-controls' }, ...controls.map((c) => c.el));
    panel.append(h('p', { class: 'statement', html: '' }, ...statement), h('div', { class: 'analysis-grid' },
        h('div', {}, canvas, seriesLegend(legendItems)), h('div', {}, ctrl, status,
            button('↻ New disturbances', () => { seed = (seed * 7919 + 13) >>> 0; panel.redraw(); }, { small: true }))));
    renderMath(panel);
    return { canvas, status };
}
const chip = (text, tone) => h('span', { class: `status-chip ${tone}` }, label(text));

// (i) loads: h' = -alpha (h - eps_h hbar) - r(t), 0 <= r <= rbar_h (the worst sign of the prediction error)
row('loads', '(i)', 'gripper loads', (panel) => {
    const s = {
        alpha: slider({ label: 'barrier gain $\\alpha$ [1/s]', min: 0.2, max: 3, step: 0.1, value: 1, format: (v) => v.toFixed(1), onInput: () => draw() }),
        eps: slider({ label: 'margin $\\eps_h$', min: 0.05, max: 0.4, step: 0.01, value: 0.15, onInput: () => draw() }),
        r: slider({ label: 'prediction error $\\bar r_h/(\\alpha\\eps_h\\bar h)$', min: 0, max: 2, step: 0.05, value: 0.6, onInput: () => draw() }),
        h0: slider({ label: 'initial value $h(0)/\\bar h$', min: -0.2, max: 1, step: 0.05, value: 0.8, onInput: () => draw() }),
    };
    const { canvas, status } = layout(panel, [label('$v=\\eps_h\\bar h-h$, $a=\\alpha$, $b=\\bar r_h/\\alpha$: the barrier value stays above $\\eps_h\\bar h-\\bar r_h/\\alpha$, and the load stays within its limit ($h\\ge0$) if $\\bar r_h\\le\\alpha\\eps_h\\bar h$.')],
    Object.values(s), [{ label: '$h/\\bar h$ (three disturbances)', color: P.gripper2 }, { label: 'bound $\\eps_h-\\bar r_h/(\\alpha\\bar h)$ and envelope (14)', color: P.ink, dash: 'dashed' },
        { label: 'margin $\\eps_h$', color: P.cbf, dash: 'dotted' }, { label: 'limit $h=0$', color: P.cbf }]);
    const plot = new LinePlot(canvas, { xLabel: 'time [s]', y: [-0.4, 1.05] });
    function draw() {
        const p = palette(), a = s.alpha.get(), eps = s.eps.get(), rbar = s.r.get() * a * eps, h0 = s.h0.get(), T = 8, dt = 0.02;
        const t = []; for (let x = 0; x <= T + 1e-9; x += dt) t.push(x);
        const series = [];
        const keep = seed;
        for (let k = 0; k < 3; k++) {
            const r = disturbance(0, rbar, 0.4 + 0.6 * k, T, dt), y = [h0];
            for (let i = 1; i < t.length; i++) y.push(y[i - 1] + dt * (-a * (y[i - 1] - eps) - r[i - 1]));
            series.push({ x: t, y, color: p.gripper2, width: 1.5, alpha: 1 - 0.25 * k });
        }
        seed = keep;
        const b = rbar / a, env = t.map((x) => eps - b - Math.exp(-a * x) * Math.max(eps - h0 - b, 0));
        series.push({ x: t, y: env, color: p.ink, dash: [5, 4], width: 1.3 });
        plot.set({ series, hlines: [{ y: eps, color: p.cbf, dash: [2, 3] }, { y: 0, color: p.cbf, dash: [], width: 1.2, label: 'limit' }],
            fills: [{ x: [0, T], lo: [-0.4, -0.4], hi: [0, 0], color: alpha(p.cbf, 0.08) }] });
        const ok = eps - b >= -1e-9;
        status.replaceChildren(chip(`bound $\\eps_h-\\bar r_h/\\alpha$ = ${fmt(eps - b, 2)} $\\bar h$`, ok ? 'good' : 'bad'),
            chip(ok ? 'the load stays within its limit' : 'the limit can be exceeded', ok ? 'good' : 'bad'));
    }
    panel.redraw = draw;
    return { draw };
});

// (ii) temperature: zeta' = kI ebar (projected on [0, 1]), ebar = ess(zeta, t) + Delta, ess decreasing with slope <= -m_e
row('temperature', '(ii)', 'temperature error', (panel) => {
    const me = 20;                                           // [C per unit of zeta]
    const s = {
        a: slider({ label: 'rate $\\bar k_Im_e$ [1/s]', min: 0.05, max: 1, step: 0.05, value: 0.3, onInput: () => draw() }),
        D: slider({ label: 'disturbance $\\bar\\Delta$ [°C]', min: 0, max: 3, step: 0.1, value: 1, format: (v) => v.toFixed(1), onInput: () => draw() }),
        L: slider({ label: 'target-driven rate $L_\\star\\rho_\\star$ [°C/s]', min: 0, max: 2, step: 0.05, value: 0.6, onInput: () => draw() }),
    };
    const { canvas, status } = layout(panel, [label('$v=|\\ess(\\zeta,t)|$, $a=\\bar k_Im_e$, $b=\\bar\\Delta+L_\\star\\rho_\\star/(\\bar k_Im_e)$: the gate integrates the mean error, and the moving target adds a lag term. Then $|\\ebar|\\le|\\ess|+\\bar\\Delta$.')],
    Object.values(s), [{ label: '$|\\ess(\\zeta,t)|$ [°C] (three disturbances)', color: P.temperature }, { label: 'bound $b$ and envelope (14)', color: P.ink, dash: 'dashed' },
        { label: 'heat-input authority $\\zeta$ (right scale ×20)', color: P.gate, dash: 'dotted' }]);
    const plot = new LinePlot(canvas, { xLabel: 'time [s]', y: [0, 22] });
    function draw() {
        const p = palette(), kI = s.a.get() / me, Db = s.D.get(), Lr = s.L.get(), T = 40, dt = 0.02, w = 0.25;
        const A = Math.min(0.4, Lr / (me * w));               // zeta*(t) = 0.5 + A sin(w t): |d ess/dt| <= m_e A w = L* rho*
        const ess = (z, t) => { const d = z - (0.5 + A * Math.sin(w * t)); return -me * d - 30 * d * d * d; };
        const t = []; for (let x = 0; x <= T + 1e-9; x += dt) t.push(x);
        const series = [], keep = seed;
        let zetaLine = null;
        for (let k = 0; k < 3; k++) {
            const D = disturbance(-Db, Db, 1 + k, T, dt);
            let z = 0.02 + 0.03 * k;
            const v = [], zs = [];
            for (let i = 0; i < t.length; i++) {
                const e = ess(z, t[i]);
                v.push(Math.abs(e)); zs.push(20 * z);
                z = Math.min(1, Math.max(0, z + dt * kI * (e + D[i])));
            }
            series.push({ x: t, y: v, color: p.temperature, width: 1.5, alpha: 1 - 0.25 * k });
            if (k === 0) zetaLine = { x: t, y: zs, color: p.gate, dash: [2, 3], width: 1.2 };
        }
        seed = keep;
        const a = s.a.get(), b = Db + Lr / a, v0 = Math.abs(ess(0.02, 0));
        series.push({ x: t, y: t.map((x) => b + Math.exp(-a * x) * Math.max(v0 - b, 0)), color: p.ink, dash: [5, 4], width: 1.3 }, zetaLine);
        plot.set({ series, hlines: [{ y: b, color: p.ink, dash: [2, 3], label: 'b' }] });
        status.replaceChildren(chip(`$b$ = ${fmt(b, 2)} °C`, ''), chip(Lr === 0 ? 'fixed target: $|\\ebar|\\le2\\bar\\Delta$, the EHCC bound' : `lag term $L_\\star\\rho_\\star/(\\bar k_Im_e)$ = ${fmt(Lr / a, 2)} °C`, ''));
    }
    panel.redraw = draw;
    return { draw };
});

// (iii) shape: d|eta|/dt <= -c_s |eta| + rbar_eta under (15)
row('shape', '(iii)', 'shape error', (panel) => {
    const s = {
        sigma: slider({ label: '$\\sigma_0$, smallest singular value of $\\mJ_s$', min: 0.1, max: 1, step: 0.02, value: 0.5, onInput: () => draw() }),
        eJ: slider({ label: 'estimation error $\\bar e_J$', min: 0, max: 0.5, step: 0.01, value: 0.08, onInput: () => draw() }),
        mu: slider({ label: 'damping $\\mu$', min: 0, max: 0.6, step: 0.01, value: 0.1, onInput: () => draw() }),
        lam: slider({ label: 'smallest gain $\\lambda_0\\xi_{\\min}$ [1/s]', min: 0.01, max: 0.5, step: 0.01, value: 0.05, onInput: () => draw() }),
        LJ: slider({ label: 'rate of change $L_J$ [1/s]', min: 0, max: 0.05, step: 0.001, value: 0.004, format: (v) => v.toFixed(3), onInput: () => draw() }),
        r: slider({ label: 'residual $\\bar r_\\eta$ [mm/s]', min: 0, max: 0.5, step: 0.01, value: 0.05, onInput: () => draw() }),
    };
    const factors = h('div', { class: 'factors' });
    const { canvas, status } = layout(panel, [label('$v=\\norm{\\bm\\eta}$ with $\\bm\\eta=\\mJ_s^\\dagger\\ve_s$, $a=c_s$, $b=\\bar r_\\eta/c_s$, where the QP returns the nominal command and (15) holds.')],
    Object.values(s), [{ label: '$\\norm{\\bm\\eta}$ [mm] (three disturbances)', color: P.shape }, { label: 'bound $\\bar r_\\eta/c_s$ and envelope (14)', color: P.ink, dash: 'dashed' }]);
    canvas.parentElement.append(factors);
    const plot = new LinePlot(canvas, { xLabel: 'time [s]', y: [0, 32] });
    function bar(name, value, max, tone) {
        const width = Math.max(0, Math.min(1, value / max));
        return h('div', { class: `factor ${tone}` }, h('span', {}, label(name)), h('div', { class: 'bar' }, h('i', { style: `width:${(100 * width).toFixed(1)}%` })), h('b', {}, fmt(value, 3)));
    }
    function draw() {
        const p = palette(), sg = s.sigma.get(), eJ = s.eJ.get(), mu = s.mu.get(), lam = s.lam.get(), LJ = s.LJ.get(), rb = s.r.get();
        const sh = sg - eJ, damp = sh > 0 ? mu * mu / (sh * sh + mu * mu) : 1, est = sh > 0 ? eJ / sh : Infinity, beta = damp + est;
        const cs = lam * (1 - beta) - LJ / sg, valid = sh > 0 && beta < 1 && cs > 0;
        factors.replaceChildren(
            bar('damping term $\\mu^2/(\\hat\\sigma_0^2+\\mu^2)$', damp, 1, ''), bar('estimation term $\\bar e_J/\\hat\\sigma_0$', est, 1, ''),
            bar('$\\beta$ (must be below 1)', beta, 1, beta < 1 ? 'result' : 'limiting'),
            bar('$c_s$ [1/s] (must be positive)', Math.max(cs, 0), Math.max(0.05, lam), cs > 0 ? 'result' : 'limiting'));
        const T = 120, dt = 0.05, t = [];
        for (let x = 0; x <= T + 1e-9; x += dt) t.push(x);
        if (!valid) {
            plot.set({ series: [], hlines: [] });
            status.replaceChildren(chip(beta >= 1 ? '$\\beta\\ge1$: (15) fails, no bound' : '$c_s\\le0$: (15) fails, no bound', 'bad'));
            return;
        }
        const series = [], keep = seed, eta0 = 25;
        for (let k = 0; k < 3; k++) {
            const r = disturbance(0, rb, 2 + 2 * k, T, dt), c = cs * (1 + 0.6 * rand()), y = [eta0 - 4 * k];
            for (let i = 1; i < t.length; i++) y.push(Math.max(0, y[i - 1] + dt * (-c * y[i - 1] + r[i - 1])));
            series.push({ x: t, y, color: p.shape, width: 1.5, alpha: 1 - 0.25 * k });
        }
        seed = keep;
        const b = rb / cs;
        series.push({ x: t, y: t.map((x) => b + Math.exp(-cs * x) * Math.max(eta0 - b, 0)), color: p.ink, dash: [5, 4], width: 1.3 });
        plot.opts.y = [0, Math.max(32, b * 1.2)];
        plot.set({ series, hlines: [{ y: b, color: p.ink, dash: [2, 3], label: 'b' }] });
        status.replaceChildren(chip(`$\\beta$ = ${fmt(beta, 2)}, $c_s$ = ${fmt(cs, 3)} 1/s`, 'good'), chip(`bound $\\bar r_\\eta/c_s$ = ${fmt(b, 1)} mm`, 'good'));
    }
    panel.redraw = draw;
    return { draw };
});

// ------------------------------------------------------------------ projection
const proj = card('The CBF-QP as a projection in the metric $H$', 'drag the nominal command and the constraint');
const pc = h('canvas', { class: 'projection' });
const pstatus = h('div', { class: 'status-row' });
const angle = slider({ label: 'direction of the barrier row', min: 0, max: 360, step: 1, value: 205, format: (v) => `${v.toFixed(0)}°`, onInput: () => drawProj() });
const offset = slider({ label: 'right-hand side $-\\alpha(h-\\eps_h\\bar h)$', description: 'positive: the barrier is inside its margin and the row requires unloading', min: -1.5, max: 1.5, step: 0.02, value: -0.6, onInput: () => drawProj() });
proj.body.append(h('div', { class: 'analysis-grid' }, h('div', {}, pc, h('div', { class: 'legend' },
    legendItem('nominal command $\\bar\\vu$', palette().shape, 'dot'), legendItem('applied command $\\tilde\\vu^\\star$', palette().gripper2, 'dot'),
    legendItem('ball with diameter $[\\bm0,\\bar\\vu]$ in $H$', palette().ink, 'dashed'), legendItem('level sets of the cost', palette().muted, 'dotted'),
    legendItem('feasible set of (12)', palette().good, 'band'))),
h('div', {}, h('p', { class: 'statement' }, label('With one barrier row $\\bm g^\\T\\tilde\\vu\\ge c$, (13) moves $\\bar\\vu$ to the feasible half-plane along $H^{-1}\\bm g$. If the zero command is feasible ($c\\le0$), $\\tilde\\vu^{\\star\\T}H\\bar\\vu\\ge\\tilde\\vu^{\\star\\T}H\\tilde\\vu^\\star$: the applied command stays in the dashed ball, and the shape error still decreases (exact estimates, no drift).')),
    angle.el, offset.el, pstatus)));
renderMath(proj.el);
function legendItem(text, color, kind) {
    const item = h('span', { class: 'legend-item' }, h('i', { class: `swatch ${kind === 'line' ? '' : kind}` }), label(text));
    item.firstChild.style.color = color;
    return item;
}
const Hm = [[1.6, 0.7], [0.7, 0.9]];
let ubar = [1.3, 0.9];
const Hinv = (() => { const d = Hm[0][0] * Hm[1][1] - Hm[0][1] * Hm[1][0]; return [[Hm[1][1] / d, -Hm[0][1] / d], [-Hm[1][0] / d, Hm[0][0] / d]]; })();
const mulH = (M, v) => [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
function drawProj() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2), w = pc.clientWidth, hh = pc.clientHeight;
    if (!w || !hh) return;
    pc.width = Math.round(w * dpr); pc.height = Math.round(hh * dpr);
    const ctx = pc.getContext('2d'), p = palette(), font = getComputedStyle(document.body).fontFamily;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const S = Math.min(w, hh) / 5.2, X = (u) => w / 2 + S * u[0], Y = (u) => hh / 2 - S * u[1];
    // grid and axes
    ctx.strokeStyle = p.grid; ctx.lineWidth = 1;
    for (let k = -4; k <= 4; k++) { ctx.beginPath(); ctx.moveTo(X([k, -3]), Y([k, -3])); ctx.lineTo(X([k, 3]), Y([k, 3])); ctx.stroke(); ctx.beginPath(); ctx.moveTo(X([-4, k]), Y([-4, k])); ctx.lineTo(X([4, k]), Y([4, k])); ctx.stroke(); }
    ctx.strokeStyle = p.gridStrong;
    ctx.beginPath(); ctx.moveTo(0, hh / 2); ctx.lineTo(w, hh / 2); ctx.moveTo(w / 2, 0); ctx.lineTo(w / 2, hh); ctx.stroke();
    // constraint g . u >= c
    const th = angle.get() * Math.PI / 180, g = [Math.cos(th), Math.sin(th)], c = offset.get();
    const base = [g[0] * c, g[1] * c], tdir = [-g[1], g[0]];
    ctx.fillStyle = alpha(p.good, 0.1);
    ctx.beginPath();
    const far = 10;
    ctx.moveTo(X([base[0] + tdir[0] * far, base[1] + tdir[1] * far]), Y([base[0] + tdir[0] * far, base[1] + tdir[1] * far]));
    ctx.lineTo(X([base[0] - tdir[0] * far, base[1] - tdir[1] * far]), Y([base[0] - tdir[0] * far, base[1] - tdir[1] * far]));
    ctx.lineTo(X([base[0] - tdir[0] * far + g[0] * far, base[1] - tdir[1] * far + g[1] * far]), Y([base[0] - tdir[0] * far + g[0] * far, base[1] - tdir[1] * far + g[1] * far]));
    ctx.lineTo(X([base[0] + tdir[0] * far + g[0] * far, base[1] + tdir[1] * far + g[1] * far]), Y([base[0] + tdir[0] * far + g[0] * far, base[1] + tdir[1] * far + g[1] * far]));
    ctx.closePath(); ctx.fill();
    ctx.strokeStyle = p.good; ctx.lineWidth = 1.8;
    ctx.beginPath(); ctx.moveTo(X([base[0] + tdir[0] * far, base[1] + tdir[1] * far]), Y([base[0] + tdir[0] * far, base[1] + tdir[1] * far]));
    ctx.lineTo(X([base[0] - tdir[0] * far, base[1] - tdir[1] * far]), Y([base[0] - tdir[0] * far, base[1] - tdir[1] * far])); ctx.stroke();
    // level sets of (u - ubar)^T H (u - ubar)
    const ellipse = (center, M, r, style, dash) => {
        // points u with (u - center)^T M (u - center) = r^2
        ctx.strokeStyle = style; ctx.setLineDash(dash); ctx.lineWidth = 1.3; ctx.beginPath();
        for (let k = 0; k <= 96; k++) {
            const a = 2 * Math.PI * k / 96, d = [Math.cos(a), Math.sin(a)], q = Math.sqrt(dot(d, mulH(M, d)));
            const u = [center[0] + r * d[0] / q, center[1] + r * d[1] / q];
            if (k) ctx.lineTo(X(u), Y(u)); else ctx.moveTo(X(u), Y(u));
        }
        ctx.stroke(); ctx.setLineDash([]);
    };
    for (const r of [0.4, 0.8, 1.2]) ellipse(ubar, Hm, r, alpha(p.muted, 0.7), [2, 3]);
    // ball with diameter [0, ubar]: (u - ubar/2)^T H (u - ubar/2) = |ubar|_H^2 / 4
    const nb = Math.sqrt(dot(ubar, mulH(Hm, ubar)));
    ellipse([ubar[0] / 2, ubar[1] / 2], Hm, nb / 2, p.ink, [6, 4]);
    // projection
    let ustar = ubar;
    if (dot(g, ubar) < c) {
        const Hg = mulH(Hinv, g), k = (c - dot(g, ubar)) / dot(g, Hg);
        ustar = [ubar[0] + k * Hg[0], ubar[1] + k * Hg[1]];
        ctx.strokeStyle = p.gripper2; ctx.lineWidth = 1.4; ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.moveTo(X(ubar), Y(ubar)); ctx.lineTo(X(ustar), Y(ustar)); ctx.stroke(); ctx.setLineDash([]);
    }
    const dotAt = (u, color, r, text, dx = 8, dy = -8) => {
        ctx.fillStyle = color; ctx.strokeStyle = p.surface; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(X(u), Y(u), r, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
        ctx.fillStyle = p.ink; ctx.font = `600 12px ${font}`; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
        ctx.fillText(text, X(u) + dx, Y(u) + dy);
    };
    dotAt([0, 0], p.ink, 3.5, '0', 7, 10);
    dotAt(ubar, p.shape, 6, 'nominal ū (drag)');
    dotAt(ustar, p.gripper2, 5.5, dot(g, ubar) < c ? 'applied u*' : 'u* = ū', 8, 14);
    const lhs = dot(ustar, mulH(Hm, ubar)), rhs = dot(ustar, mulH(Hm, ustar)), zeroFeasible = c <= 0, inBall = lhs >= rhs - 1e-9;
    pstatus.replaceChildren(
        chip(zeroFeasible ? 'zero command feasible' : 'zero command infeasible: the row requires unloading', zeroFeasible ? 'good' : 'on'),
        chip(`$\\tilde\\vu^{\\star\\T}H\\bar\\vu$ = ${fmt(lhs, 2)}, $\\tilde\\vu^{\\star\\T}H\\tilde\\vu^\\star$ = ${fmt(rhs, 2)}`, inBall ? 'good' : 'bad'),
        chip(inBall ? 'applied command inside the ball' : 'applied command outside the ball', inBall ? 'good' : 'bad'));
}
let dragging = false;
const toU = (e) => { const r = pc.getBoundingClientRect(), S = Math.min(r.width, r.height) / 5.2; return [(e.clientX - r.left - r.width / 2) / S, -(e.clientY - r.top - r.height / 2) / S]; };
pc.addEventListener('pointerdown', (e) => { dragging = true; pc.setPointerCapture(e.pointerId); ubar = toU(e); drawProj(); });
pc.addEventListener('pointermove', (e) => { if (dragging) { ubar = toU(e); drawProj(); } });
pc.addEventListener('pointerup', () => { dragging = false; });
new ResizeObserver(() => drawProj()).observe(pc);

// ------------------------------------------------------------------ measured scope (Sec. VI)
const scope = card('What the simulations show (Sec. VI)', 'where the assumptions hold');
const item = (tone, text) => h('li', {}, h('span', { class: `status-chip ${tone}` }, tone === 'good' ? 'holds' : 'partly'), h('span', {}, label(text)));
scope.body.append(h('ul', { class: 'scope-list' },
    item('good', 'Loads (i): no gripper load exceeds its limit in the 33 runs of the complete controller (the largest reaches 97%), and (13) is always feasible without slack. The prediction error stays below $\\alpha\\eps_h\\bar h$ in at least 99.9% of the <span class="sc">Form</span> periods; without the wrench-drift estimate, a load exceeds its limit in 3 of 15 runs.'),
    item('warn', 'Temperature (ii): in <span class="sc">Hold</span>, the heat-input authority stays saturated at $\\zeta=1$ most of the time, so the condition $\\zeta^\\star\\in(0,1)$ of Assumption 1 is not met; the formed region stays near the lower bound of the process window.'),
    item('warn', 'Projection: the zero command is feasible in 80 to 89% of the <span class="sc">Form</span> periods, but only 9% for the PLA plate, whose loads stay at the barrier margins.'),
    item('warn', 'Shape (iii): with $\\mJ_s\\in\\R^{3K\\times12}$, the bound covers only the component of $\\ve_s$ in the range of $\\mJ_s$.')));
for (const el of scope.body.querySelectorAll('li > span:last-child')) el.innerHTML = el.innerHTML.replace(/&lt;span class="sc"&gt;(\w+)&lt;\/span&gt;/g, '<span class="sc">$1</span>');

ws.append(thm.el, proj.el, scope.el);
for (const r of rows) r.panel.redraw = r.panel.redraw || r.api.draw;
select('loads');
onThemeChange(() => { for (const r of rows) if (!r.panel.hidden) r.api.draw(); drawProj(); });
