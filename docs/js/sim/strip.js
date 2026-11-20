// The method of Sec. IV on a strip seen from the side (page 2). It runs in the browser and under Node.js.
//
// Plant: a strip of N elements between two grippers, bent in its plane. Gripper 1 is fixed; gripper 2 turns by
// Theta relative to gripper 1 and follows the strip (pure bending: the moment M is the same in every element).
// Each element has a rest curvature kbar and the bending stiffness k = E(T, chi) I, so its curvature is
// kbar + M / k and sum(kappa ds) = Theta. The rest curvature evolves by the three laws of the paper's simulator
// (thermoshape/shell.py, (S2.3) of the supplementary material): setting, viscous flow, and glassy yield; setting freezes the elastic
// curvature as the stiffness rises on cooling, so that a bend formed hot is kept after release. The temperature
// follows (1) along the strip with the jet flux of the paper's heat gun, and chi follows the law of the supplementary material S2. The constitutive
// laws (S2.2)-(S2.3) and their parameters are those of thermoshape/materials.py.
//
// Controller: the laws of Sec. IV with one input, the turning rate of gripper 2 (scaled twist u = l_c dTheta/dt):
// strain demand (4) and forming region (5), temperature target (6), EHCC (7) along the strip, the estimator (8)
// with a temperature-dependent prior, the gain schedule (9), the nominal law (10), and the CBF-QP (11)-(13) on the
// gripper moment. The features are K points of the strip in the frame of gripper 1. The controller sees noisy
// measurements and the datasheet values only (process window, T_f, T_g, glassy modulus, yield strain); its prior
// uses an uncalibrated modulus curve (transition 3 C off, magnitude 30 % off).

export const PHASES = ['form', 'hold', 'cool', 'released'];

// sheets of the strip scenarios of the paper (Table II); the PLA plate is replaced by a strip
export const SHEETS = {
    PETG: { L: 0.28, b: 0.06, h: 0.003, grasp: 0.04, mbar: 1.0, P: 300 },
    PMMA: { L: 0.32, b: 0.05, h: 0.003, grasp: 0.04, mbar: 1.2, P: 600 },
    PC: { L: 0.36, b: 0.04, h: 0.002, grasp: 0.04, mbar: 0.25, P: 600 },
    PVC: { L: 0.30, b: 0.08, h: 0.004, grasp: 0.045, mbar: 2.5, P: 450 },
    PLA: { L: 0.28, b: 0.06, h: 0.003, grasp: 0.04, mbar: 1.0, P: 250 },
};

// targets: curvature profiles along u = s - L/2 (targets.py: fold_profile, arc_profile). With one input and pure
// bending, the moment has one sign along the strip, so every bend of a target turns the same way (no Z-fold).
const logistic = (z) => 1 / (1 + Math.exp(-Math.max(-60, Math.min(60, z))));
const box = (u, a, b, edge) => logistic((u - a) / edge) * logistic((b - u) / edge);
export const TARGETS = {
    fold: { label: '90° fold', kappa: (u) => (-Math.PI / 2) / 0.03 * box(u, -0.015, 0.015, 0.0024) },
    two: { label: 'two 45° folds', kappa: (u) => (-Math.PI / 4) / 0.026 * (box(u, -0.058, -0.032, 0.00208) + box(u, 0.032, 0.058, 0.00208)) },
    arc: { label: '125° arc', kappa: (u) => (-1 / 0.046) * box(u, -0.05, 0.05, 0.004) },
};

// ------------------------------------------------------------------ material laws (materials.py)
export function materialLaws(m) {
    const glassy = (T) => m.E_glassy * Math.max(0.5, 1 - 0.003 * (T - 23));
    return {
        modulus(T, chi = 0) {                                   // (S2.2)
            const Er = m.E_rubbery * Math.max(1 + m.a_chi * chi, 0.05);
            return Er + (glassy(T) - Er) * logistic((m.T_g - T) / m.dT_g);
        },
        tau(T, chi = 0) {                                       // flow law of (S2.3)
            let tau = m.tau_flow * 10 ** (-(T - m.T_flow) / m.flow_decade);
            if (m.overheat === 'crystallize') tau *= 1 + 200 * chi;
            return Math.min(1e12, Math.max(1e-2, tau));
        },
        yieldStrain(T) { return 0.30 + (m.eps_yield - 0.30) * logistic((m.T_g - T) / m.dT_g); },   // yield of (S2.3)
        overheat(T) {                                           // rate r(T) of chi
            if (m.overheat === 'crystallize') return m.over_rate * Math.exp(-(((T - m.T_over) / m.over_width) ** 2));
            return m.over_rate * Math.exp(Math.max(-40, Math.min(3, (T - m.T_over) / m.over_width)));
        },
    };
}

// a small deterministic generator (the runs are reproducible)
function gaussian(seed) {
    let s = seed >>> 0 || 1;
    const u = () => { s = (s * 1664525 + 1013904223) >>> 0; return (s + 0.5) / 4294967296; };
    return () => Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u());
}

export const DEFAULTS = {
    material: 'PETG', target: 'fold', N: 70, K: 9, dt: 0.1, seed: 1, mbar: null, mbarShare: 0.3,
    heat: 'ehcc',            // ehcc | off | open_loop | uniform
    cbf: true, prior: 'thermal', schedule: true, driftAll: false, cooling: 'ramp',
    t_form: 240, t_hold: 90, t_post: 20,
};

export class StripSim {
    constructor(data, options = {}) {
        const o = { ...DEFAULTS, ...options };
        this.o = o;
        const p = data.params, m = data.materials[o.material], sh = SHEETS[o.material];
        this.p = p; this.m = m; this.sheet = sh; this.law = materialLaws(m); this.tol = 0.003;
        this.T_lo = m.window[0]; this.T_hi = m.window[1]; this.T_f = m.T_form; this.T_g = m.T_g; this.T_amb = p.T_amb;
        // geometry
        const N = o.N;
        this.N = N; this.ds = sh.L / N; this.I = sh.b * sh.h ** 3 / 12;
        this.s = Float64Array.from({ length: N }, (_, e) => (e + 0.5) * this.ds);     // element centres
        this.grasped = Uint8Array.from(this.s, (s) => s < sh.grasp || s > sh.L - sh.grasp);
        const margin = p.demand.grasp_margin;
        this.excluded = Uint8Array.from(this.s, (s) => s < sh.grasp + margin || s > sh.L - sh.grasp - margin);
        this.free = [...this.s.keys()].filter((e) => !this.grasped[e]);
        this.kstar = Float64Array.from(this.s, (s, e) => (this.grasped[e] ? 0 : TARGETS[o.target].kappa(s - sh.L / 2)));
        // features: K points of the free span, in the frame of gripper 1 (its clamp ends at s = grasp)
        this.featIdx = Array.from({ length: o.K }, (_, j) => {
            const s = sh.grasp + (j + 1) * (sh.L - 2 * sh.grasp) / (o.K + 1);
            return Math.min(N, Math.round(s / this.ds));                                  // node index (0..N)
        });
        this.sStar = this.features(this.shape(this.kstar));
        // moment limit: by default a share of the moment that bends the cold strip to the target elastically
        let turn = 0, span = 0;
        for (const e of this.free) { turn += Math.abs(this.kstar[e]) * this.ds; span += this.ds; }
        this.Mcold = this.law.modulus(p.T_amb) * this.I * turn / span;
        this.sheet = { ...sh, mbar: o.mbar ?? Math.round(o.mbarShare * this.Mcold * 100) / 100 };
        // plant state
        this.T = new Float64Array(N).fill(this.T_amb);
        this.chi = new Float64Array(N);
        this.kbar = new Float64Array(N);
        this.k = Float64Array.from(this.T, (T) => this.law.modulus(T) * this.I);
        this.Theta = 0; this.M = 0; this.released = false;
        this.kappa = new Float64Array(N);
        // heat gun (thermal.py) and EHCC (ehcc.py)
        const hc = p.heater, ec = p.ehcc;
        this.heater = { P: sh.P, eta_max: hc.eta_max, eta_min: hc.eta_min, sigma_min: hc.sigma_min, sigma_max: hc.sigma_max,
            d_min: hc.d_min, d_max: hc.d_max, T_src: m.T_src };
        this.focal = sh.L / 2; this.d = hc.d_max; this.d_lb = ec.d_lb0; this.power = 0; this.gunOn = false;
        this.Kmodes = ec.K; this.ck = new Float64Array(ec.K); this.Lambda = Float64Array.from({ length: ec.K }, (_, k) => (1 + k * k) ** -ec.s);
        // controller state
        this.Ts = new Float64Array(N).fill(this.T_amb);
        this.forming = new Uint8Array(N); this.formed = new Uint8Array(N);
        this.lc = p.estimator.l_c;
        this.noise = gaussian(o.seed);
        this.hist = [];                                     // measured y = [s; M] and integrated scaled input q
        this.q = 0;
        const J0 = this.prior();
        this.J0 = J0; this.Jhat = J0.slice(); this.dhat = new Float64Array(2 * o.K + 1);
        this.lam = 0; this.xi = 0; this.zeta = 0; this.u = 0; this.uNom = 0; this.active = false; this.relaxed = false;
        // supervisor
        this.t = 0; this.phase = 'form'; this.holdTime = 0; this.tReached = null; this.tCool = null; this.tRelease = null;
        this.done = false; this.Tc = this.T_f;
        const c = p.cooling, top = this.T_g + c.above;
        this.cool = { t1: Math.max(this.T_f - top, 0) / c.rate_fast, top, t2: 0, teq: 0 };
        this.cool.t2 = this.cool.t1 + (c.above + c.below) / c.rate_slow;
        this.cool.teq = this.cool.t1 + c.equalize;
        this.log = { t: [], phase: [], e_feat: [], T_core: [], T_c: [], xi: [], zeta: [], load: [], Jw: [], Jw_hat: [], Jw0: [], power: [], active: [], u: [], uNom: [] };
        this.equilibrium();
    }

    // ---------------------------------------------------------------- geometry
    // node positions (N + 1 nodes) in the frame of gripper 1 for element curvatures kappa
    shape(kappa) {
        const N = this.N, ds = this.ds, x = new Float64Array(N + 1), z = new Float64Array(N + 1);
        const g = Math.round(this.sheet.grasp / ds);                 // gripper 1 clamps nodes 0..g along -x
        let a = 0;
        for (let e = g; e < N; e++) {
            const a1 = a + kappa[e] * ds, am = 0.5 * (a + a1);
            x[e + 1] = x[e] + ds * Math.cos(am); z[e + 1] = z[e] + ds * Math.sin(am);
            a = a1;
        }
        a = 0;
        for (let e = g - 1; e >= 0; e--) { x[e] = x[e + 1] - ds; z[e] = z[e + 1]; }
        return { x, z };
    }

    features(shape) {
        const out = new Float64Array(2 * this.o.K);
        this.featIdx.forEach((i, j) => { out[2 * j] = shape.x[i]; out[2 * j + 1] = shape.z[i]; });
        return out;
    }

    // d(features)/d(Theta) when a turn dTheta is shared by the elements in proportion to w_e (sum w_e ds = 1)
    featureSensitivity(shape, w) {
        const K = this.o.K, ds = this.ds, out = new Float64Array(2 * K);
        for (let e = 0; e < this.N; e++) {
            if (!w[e]) continue;
            const xe = 0.5 * (shape.x[e] + shape.x[e + 1]), ze = 0.5 * (shape.z[e] + shape.z[e + 1]), dphi = w[e] * ds;
            this.featIdx.forEach((i, j) => {
                if (i <= e) return;                                  // points before the element do not move
                out[2 * j] += -dphi * (shape.z[i] - ze);
                out[2 * j + 1] += dphi * (shape.x[i] - xe);
            });
        }
        return out;
    }

    // Jacobian [J_s; J_w] of y = [s; M] in the scaled input u = l_c dTheta/dt, for the element stiffnesses k
    jacobian(k, shape) {
        let C = 0;
        for (const e of this.free) C += this.ds / k[e];
        const w = new Float64Array(this.N);
        for (const e of this.free) w[e] = (1 / k[e]) / C;
        const Js = this.featureSensitivity(shape, w);
        const J = new Float64Array(2 * this.o.K + 1);
        for (let j = 0; j < Js.length; j++) J[j] = Js[j] / this.lc;
        J[Js.length] = 1 / (C * this.lc);
        return J;
    }

    // prior J_0(t): an uncalibrated reduced-order model, from the measured temperature and shape
    prior() {
        const shape = this.shape(this.kappa || new Float64Array(this.N)), I = this.I;
        const kp = new Float64Array(this.N);
        for (let e = 0; e < this.N; e++) {
            const T = this.o.prior === 'cold' ? this.T_amb : (this.Tmeas ? this.Tmeas[e] : this.T[e]);
            kp[e] = 0.7 * this.law.modulus(T + 3) * I;
        }
        return this.jacobian(kp, shape);
    }

    trueJacobian() { return this.jacobian(this.k, this.shape(this.kappa)); }

    // ---------------------------------------------------------------- plant
    equilibrium() {
        const N = this.N, ds = this.ds;
        if (this.released) {
            this.M = 0;
            for (let e = 0; e < N; e++) this.kappa[e] = this.grasped[e] && e < N / 2 ? 0 : this.kbar[e];
            return;
        }
        let C = 0, R = 0;
        for (const e of this.free) { C += ds / this.k[e]; R += this.kbar[e] * ds; }
        this.M = (this.Theta - R) / C;
        for (let e = 0; e < N; e++) this.kappa[e] = this.grasped[e] ? 0 : this.kbar[e] + this.M / this.k[e];
    }

    stepPlant(dt) {
        const N = this.N, ds = this.ds, m = this.m, sh = this.sheet, law = this.law, Tamb = this.T_amb;
        // heat equation (1) along the strip: conduction, convection, grasp sinks, jet flux (thermal.py)
        const C = m.rho * m.c * sh.h, Kc = m.kappa * sh.h / (ds * ds), q = this.flux();
        const n = 2, h = dt / n, T = this.T;
        for (let it = 0; it < n; it++) {
            const dT = new Float64Array(N);
            for (let e = 0; e < N; e++) {
                const left = e > 0 ? T[e - 1] : T[e], right = e < N - 1 ? T[e + 1] : T[e];
                const sink = this.grasped[e] && !this.released ? 300 : 0;
                dT[e] = (Kc * (left - 2 * T[e] + right) + q[e] - (30 + sink) * (T[e] - Tamb)) / C;
            }
            for (let e = 0; e < N; e++) T[e] = Math.max(Tamb - 5, T[e] + h * dT[e]);
        }
        for (let e = 0; e < N; e++) this.chi[e] = Math.min(1, this.chi[e] + dt * law.overheat(T[e]) * (1 - this.chi[e]));
        // new stiffness; setting, (S2.3): where the stiffness rises, the elastic curvature is frozen at constant moment
        for (let e = 0; e < N; e++) {
            const kNew = law.modulus(T[e], this.chi[e]) * this.I;
            if (kNew > this.k[e] && !this.grasped[e]) this.kbar[e] = this.kappa[e] - (this.k[e] / kNew) * (this.kappa[e] - this.kbar[e]);
            this.k[e] = kNew;
        }
        this.equilibrium();
        // viscous flow and glassy yield, (S2.3), of the rest curvature, then the new equilibrium
        for (const e of this.free) {
            const el = this.kappa[e] - this.kbar[e];
            let kb = this.kbar[e] + el * (1 - Math.exp(-dt / law.tau(T[e], this.chi[e])));
            const limit = law.yieldStrain(T[e]) * 2 / sh.h, rest = this.kappa[e] - kb;
            if (Math.abs(rest) > limit) kb = this.kappa[e] - Math.sign(rest) * limit;
            this.kbar[e] = kb;
        }
        this.equilibrium();
    }

    // absorbed flux of the jet [W/m^2] (thermal.py gun_flux, across the width of the strip)
    flux() {
        const N = this.N, q = new Float64Array(N);
        this.power = 0;
        if (!this.gunOn) return q;
        const H = this.heater, r = Math.min(1, Math.max(0, (this.d - H.d_min) / (H.d_max - H.d_min)));
        const eta = H.eta_max + (H.eta_min - H.eta_max) * r, sigma = H.sigma_min + (H.sigma_max - H.sigma_min) * r;
        const across = erf(this.sheet.b / (2 * Math.SQRT2 * sigma)) / this.sheet.b;
        for (let e = 0; e < N; e++) {
            const ds = this.s[e] - this.focal;
            const K = Math.exp(-ds * ds / (2 * sigma * sigma)) / (Math.sqrt(2 * Math.PI) * sigma);
            const absorbed = Math.max(H.T_src - this.T[e], 0) / (H.T_src - this.T_amb);
            q[e] = H.P * eta * K * across * absorbed;
            this.power += q[e] * this.sheet.b * this.ds;
        }
        return q;
    }

    // ---------------------------------------------------------------- measurements
    measure() {
        const sx = this.p.sensing?.sigma_x ?? 0.0005, sT = 0.4, sm = 0.004 * this.sheet.mbar;
        const shape = this.shape(this.kappa);
        const y = this.features(shape);
        for (let j = 0; j < y.length; j++) y[j] += 0.4 * sx * this.noise();
        this.Tmeas = Float64Array.from(this.T, (T) => T + sT * this.noise());
        const M = this.M + sm * this.noise();
        return { y, M, shape };
    }

    // ---------------------------------------------------------------- controller
    demand(shape) {                                          // (4): bending term on the measured shape, filtered
        const N = this.N, ds = this.ds, eps = new Float64Array(N);
        for (let e = 1; e < N - 1; e++) {
            const t0 = Math.atan2(shape.z[e] - shape.z[e - 1], shape.x[e] - shape.x[e - 1]);
            const t1 = Math.atan2(shape.z[e + 2] - shape.z[e + 1], shape.x[e + 2] - shape.x[e + 1]);
            let d = t1 - t0; d = Math.atan2(Math.sin(d), Math.cos(d));
            eps[e] = 0.5 * this.sheet.h * Math.abs(this.kstar[e] - d / (2 * ds));
        }
        return smooth(smooth(eps));                          // S^2
    }

    target(eps, dt) {                                        // (5) and (6)
        const c = this.p.demand, N = this.N, o = this.o;
        let F;
        if (o.heat === 'off') {
            F = new Uint8Array(N);
        } else if (o.heat === 'uniform') {
            F = Uint8Array.from(this.excluded, (x) => (x ? 0 : 1));
            this.forming = F; this.formed = F;
        } else if (this.phase === 'form') {
            for (let e = 0; e < N; e++) {
                const on = (eps[e] > c.eps_on || (this.forming[e] && eps[e] > c.eps_off)) && !this.excluded[e];
                this.forming[e] = on ? 1 : 0;
                if (on) this.formed[e] = 1;
            }
            F = this.formed;
        } else {
            F = this.formed;
        }
        // graded indicator: dilated by one element, smoothed twice, flat top c = 1.3
        let level = Float64Array.from(F, (x, e) => (x || F[e - 1] || F[e + 1] ? 1 : 0));
        level = smooth(smooth(level));
        const Tc = this.Tc, any = F.some((x) => x);
        for (let e = 0; e < N; e++) {
            const raw = any && !this.excluded[e] ? this.T_amb + (Tc - this.T_amb) * Math.min(1, c.top * level[e]) : this.T_amb;
            this.Ts[e] += Math.max(-c.rate * dt, Math.min(c.rate * dt, raw - this.Ts[e]));     // rate limiter
        }
    }

    ehcc(dt) {                                               // (7) and the ergodic law, along the strip
        const N = this.N, ds = this.ds, L = this.sheet.L, ec = this.p.ehcc, H = this.heater, Tm = this.Tmeas;
        const roi = Uint8Array.from(this.Ts, (v) => (v > this.T_amb + 0.01 ? 1 : 0));
        const area = roi.reduce((a, r) => a + r, 0) * ds;
        if (!area || this.o.heat === 'off') { this.gunOn = false; this.d = H.d_max; return; }
        this.gunOn = true;
        const e = Float64Array.from(this.Ts, (v, i) => v - Tm[i]);
        const ePlus = Float64Array.from(e, (v, i) => (roi[i] ? Math.max(v, 0) : 0));
        let mass = 0, mean = 0;
        for (let i = 0; i < N; i++) { mass += ePlus[i] * ds; if (roi[i]) mean += e[i] * ds; }
        mean /= area;
        const open = this.o.heat === 'open_loop';
        // coverage density Phi (open loop: uniform on the region of interest)
        const Phi = Float64Array.from(ePlus, (v, i) => (open ? roi[i] / area : (mass > 1e-9 ? v / mass : roi[i] / area)));
        const K = this.Kmodes, phi = new Float64Array(K);
        const basis = (k, s) => (k === 0 ? 1 / Math.sqrt(L) : Math.sqrt(2 / L) * Math.cos(k * Math.PI * s / L));
        for (let k = 0; k < K; k++) for (let i = 0; i < N; i++) phi[k] += Phi[i] * basis(k, this.s[i]) * ds;
        for (let k = 0; k < K; k++) this.ck[k] += dt * (basis(k, this.focal) - this.ck[k]) / ec.tau_c;   // fading memory
        let B = 0, Erg = 0;
        for (let k = 1; k < K; k++) {
            const diff = this.ck[k] - phi[k];
            Erg += this.Lambda[k] * diff * diff;
            B += this.Lambda[k] * diff * (-Math.sqrt(2 / L) * (k * Math.PI / L) * Math.sin(k * Math.PI * this.focal / L));
        }
        this.ergodic = Erg;
        const lo = this.sheet.grasp + this.p.demand.grasp_margin, hi = L - lo;
        if (Math.abs(B) > 1e-12) this.focal = Math.min(hi, Math.max(lo, this.focal - ec.u_max * dt * Math.sign(B)));
        // nozzle distance (7)
        if (open) { this.d = H.d_min; this.zeta = 1; return; }
        const ep = ePlus[Math.min(N - 1, Math.max(0, Math.floor(this.focal / ds)))];
        let Tmax = -Infinity;
        for (let i = 0; i < N; i++) if (this.Ts[i] > Tmax) Tmax = this.Ts[i];
        const emax = Math.max(Tmax - this.T_amb, 1e-6);
        this.d_lb = Math.min(H.d_max, Math.max(H.d_min, this.d_lb - ec.k_I * mean * dt));
        this.d = H.d_max - (H.d_max - this.d_lb) * Math.min(ep / emax, 1);
        this.zeta = (H.d_max - this.d_lb) / (H.d_max - H.d_min);
        this.meanError = mean;
    }

    estimate(meas) {                                         // (8)
        const est = this.p.estimator, K2 = 2 * this.o.K, n = K2 + 1, N = est.window, Nd = est.drift_window, dt = this.o.dt;
        const y = new Float64Array(n);
        y.set(meas.y); y[K2] = meas.M;
        this.hist.push({ y, q: this.q });
        if (this.hist.length > N + 1) this.hist.shift();
        const J0 = this.prior();
        // (8.4): follow the prior, the correction leaks
        for (let i = 0; i < n; i++) this.Jhat[i] = J0[i] + (1 - est.leak) * (this.Jhat[i] - this.J0[i]);
        this.J0 = J0;
        for (let i = 0; i < K2; i++) this.dhat[i] *= 1 - est.drift_leak;
        if (this.hist.length < N + 1) return;
        const a = this.hist[0], b = this.hist[N], dq = b.q - a.q;
        const ad = this.hist[N - Nd], dqd = b.q - ad.q;
        if (Math.abs(dq) < est.standstill) {                 // (8.1) shape drift on windows of small motion
            for (let i = 0; i < K2; i++) {
                const r = (b.y[i] - a.y[i]) - this.Jhat[i] * dq - this.dhat[i] * N * dt;
                this.dhat[i] += est.gain * r / (N * dt);
            }
        }
        this.dhat[K2] = Math.abs(dqd) < est.min_motion ? ((b.y[K2] - ad.y[K2]) - this.Jhat[K2] * dqd) / (Nd * dt) : 0;   // (8.2)
        if (Math.abs(dq) >= est.min_motion) {                // (8.3) Broyden on windows of large motion
            for (let i = 0; i < n; i++) {
                const dd = i < K2 ? this.dhat[i] : this.dhat[K2];
                const r = (b.y[i] - a.y[i]) - this.Jhat[i] * dq - dd * N * dt;
                this.Jhat[i] += est.gain * r * dq / (dq * dq);
            }
        }
    }

    control(meas) {                                          // (9), (10), (11)-(13)
        const K2 = 2 * this.o.K, sv = this.p.servo, br = this.p.barrier, sh = this.sheet;
        // (9) process-window area fraction of the forming region
        const region = this.phase === 'form' ? this.forming : this.formed;
        let A = 0, In = 0;
        for (let e = 0; e < this.N; e++) {
            if (!region[e]) continue;
            A += 1;
            const T = this.Tmeas[e];
            if (this.phase === 'cool' ? T >= this.T_g : T >= this.T_lo && T <= this.T_hi) In += 1;
        }
        this.xi = A ? In / A : (this.o.heat === 'off' ? 1 : 0);
        const ximin = this.p.readiness_min;
        this.lam = sv.gain * (this.o.schedule ? ximin + (1 - ximin) * this.xi : 1);
        // (10) damped least squares on the feature error
        const es = new Float64Array(K2);
        for (let i = 0; i < K2; i++) es[i] = this.sStar[i] - meas.y[i];
        this.eFeat = Math.sqrt(es.reduce((a, v) => a + v * v, 0) / this.o.K);
        const useDrift = this.phase === 'form' || this.o.driftAll;
        let JtJ = 0, Jte = 0;
        for (let i = 0; i < K2; i++) { JtJ += this.Jhat[i] ** 2; Jte += this.Jhat[i] * (this.lam * es[i] - (useDrift ? this.dhat[i] : 0)); }
        const mu2 = (sv.mu ** 2) * JtJ, Hm = JtJ + mu2;
        const uBar = Jte / Hm;
        this.uNom = uBar;
        // (12)-(13): one-sided moment barriers h = mbar -+ M, two rows each; speed limit
        let lo = -sv.u_max, hi = sv.u_max;
        const rows = [];
        if (this.o.cbf) {
            for (const sign of [1, -1]) {
                const h = sh.mbar - sign * meas.M, gradJ = -sign * this.Jhat[K2];
                const drift = Math.min(0, -sign * this.dhat[K2]);
                const rhs = -br.alpha * (h - br.eps * sh.mbar);
                for (const kf of [1 - br.eps_J, 1 + br.eps_J]) rows.push({ a: kf * gradJ, b: rhs - kf * drift });
            }
        }
        for (const r of rows) {                              // a u >= b
            if (Math.abs(r.a) < 1e-12) continue;
            if (r.a > 0) lo = Math.max(lo, r.b / r.a); else hi = Math.min(hi, r.b / r.a);
        }
        this.relaxed = false;
        let u;
        if (lo <= hi) {
            u = Math.min(hi, Math.max(lo, uBar));
        } else {                                             // infeasible: slack on the barrier rows
            this.relaxed = true;
            let best = 0, bestCost = Infinity;
            for (let k = 0; k <= 200; k++) {
                const v = -sv.u_max + 2 * sv.u_max * k / 200;
                let cost = Hm * (v - uBar) ** 2;
                for (const r of rows) cost += br.slack_weight * Math.max(0, r.b - r.a * v) ** 2;
                if (cost < bestCost) { bestCost = cost; best = v; }
            }
            u = best;
        }
        this.active = Math.abs(u - uBar) > 1e-9 && !this.relaxed;
        this.u = u;
        return u;
    }

    supervisor(dt) {
        const o = this.o, c = this.p.cooling;
        if (this.phase === 'form') {
            this.holdTime = this.eFeat < this.tol ? this.holdTime + dt : 0;
            if (this.holdTime >= 5) { this.phase = 'hold'; this.tReached = this.t; this.phaseStart = this.t; }
            else if (this.t >= o.t_form) { this.phase = 'cool'; this.tCool = this.t; this.phaseStart = this.t; }
        } else if (this.phase === 'hold') {
            if (this.t - this.phaseStart >= o.t_hold) { this.phase = 'cool'; this.tCool = this.t; this.phaseStart = this.t; }
        } else if (this.phase === 'cool') {
            let A = 0, S = 0;
            for (let e = 0; e < this.N; e++) if (this.formed[e]) { A += 1; S += this.Tmeas[e]; }
            const mean = A ? S / A : this.T_amb;
            if (mean < this.T_g - c.end_margin || this.t - this.phaseStart > 600) {
                this.phase = 'released'; this.tRelease = this.t; this.phaseStart = this.t; this.released = true;
                this.equilibrium();
                this.eRel = this.releasedError();
            }
        } else if (this.t - this.phaseStart >= o.t_post) {
            this.done = true;
        }
        // setpoint T_c of the phase (cooling schedule of Sec. IV-A)
        if (this.phase === 'cool') {
            const tc = this.t - this.phaseStart, cl = this.cool;
            let Tc = null;
            if (o.cooling === 'ramp') Tc = tc <= cl.t1 ? this.T_f - c.rate_fast * tc : (tc <= cl.t2 ? cl.top - c.rate_slow * (tc - cl.t1) : null);
            else if (o.cooling === 'hold') Tc = tc <= cl.t1 ? this.T_f - c.rate_fast * tc : (tc <= cl.teq ? cl.top : null);
            this.Tc = Tc === null ? this.T_amb : Tc;
            this.coolOff = Tc === null;
        } else if (this.phase === 'released') {
            this.Tc = this.T_amb; this.coolOff = true;
        } else {
            this.Tc = this.T_f; this.coolOff = false;
        }
    }

    // RMS distance of all nodes to the target after rigid alignment (e_rel)
    releasedError() {
        const a = this.shape(this.kappa), b = this.shape(this.kstar), n = this.N + 1;
        let ax = 0, az = 0, bx = 0, bz = 0;
        for (let i = 0; i < n; i++) { ax += a.x[i]; az += a.z[i]; bx += b.x[i]; bz += b.z[i]; }
        ax /= n; az /= n; bx /= n; bz /= n;
        let sxx = 0, sxz = 0;
        for (let i = 0; i < n; i++) {
            const px = a.x[i] - ax, pz = a.z[i] - az, qx = b.x[i] - bx, qz = b.z[i] - bz;
            sxx += px * qx + pz * qz; sxz += px * qz - pz * qx;
        }
        const th = Math.atan2(sxz, sxx), c = Math.cos(th), s = Math.sin(th);
        let err = 0;
        for (let i = 0; i < n; i++) {
            const px = a.x[i] - ax, pz = a.z[i] - az;
            const rx = c * px - s * pz, rz = s * px + c * pz;
            err += (rx - (b.x[i] - bx)) ** 2 + (rz - (b.z[i] - bz)) ** 2;
        }
        return Math.sqrt(err / n);
    }

    step() {
        if (this.done) return;
        const dt = this.o.dt;
        const meas = this.measure();
        this.supervisor(dt);
        if (this.phase !== 'released') {
            // temperature target and EHCC
            const eps = this.demand(meas.shape);
            this.eps = eps;
            if (this.phase === 'cool' && this.coolOff) {
                this.Ts.fill(this.T_amb);
                this.gunOn = false; this.d = this.heater.d_max;
            } else {
                this.target(eps, dt);
                this.ehcc(dt);
            }
            // shape control
            this.estimate(meas);
            const u = this.control(meas);
            this.Theta += u * dt / this.lc;
            this.q += u * dt;
        } else {
            this.gunOn = false; this.u = 0;
        }
        this.stepPlant(dt);
        this.t += dt;
        this.record(meas);
    }

    record(meas) {
        const L = this.log, sh = this.sheet;
        let A = 0, S = 0;
        for (let e = 0; e < this.N; e++) if (this.formed[e]) { A += 1; S += this.T[e]; }
        const J = this.trueJacobian(), K2 = 2 * this.o.K;
        L.t.push(this.t); L.phase.push(PHASES.indexOf(this.phase));
        L.e_feat.push(this.phase === 'released' ? this.eRel : this.eFeat ?? NaN);
        L.T_core.push(A ? S / A : NaN); L.T_c.push(this.gunOn || this.phase === 'form' || this.phase === 'hold' ? this.Tc : NaN);
        L.xi.push(this.xi); L.zeta.push(this.zeta); L.load.push(Math.abs(this.M) / sh.mbar);
        L.Jw.push(J[K2]); L.Jw_hat.push(this.Jhat[K2]); L.Jw0.push(this.J0[K2]);
        L.power.push(this.power); L.active.push(this.active ? 1 : (this.relaxed ? 2 : 0)); L.u.push(this.u); L.uNom.push(this.uNom);
    }
}

function smooth(v) {
    const n = v.length, out = new Float64Array(n);
    for (let i = 0; i < n; i++) {
        const a = v[Math.max(0, i - 1)], b = v[Math.min(n - 1, i + 1)];
        out[i] = 0.25 * a + 0.5 * v[i] + 0.25 * b;
    }
    return out;
}

// Abramowitz-Stegun 7.1.26
function erf(x) {
    const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
    return s * y;
}
