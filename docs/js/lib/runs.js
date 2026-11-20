// The simulation runs of the paper (outputs/<key>/run.npz), exported by examples/export_web_data.py
// to docs/data/run_<key>.js: frames of the sheet, the robots and the heat gun, and the logs of the controller.
import { loadBlob } from './shell.js';

export const PHASES = ['form', 'hold', 'cool', 'released'];
export const PHASE_LABEL = { form: 'Form', hold: 'Hold', cool: 'Cool', released: 'Released' };

const runs = {};

export function loadRun(key) {
    if (!runs[key]) runs[key] = loadBlob(`run_${key}`).then((blob) => new Run(blob));
    return runs[key];
}

export function loadCell() { return loadBlob('cell'); }

export class Run {
    constructor(blob) {
        this.meta = blob.meta;
        this.blob = blob;
        const a = (name) => blob[name]?.data;
        this.n = blob.T.shape[1];
        this.frames = blob.t.shape[0];
        this.t = a('t');
        this.phase = a('phase');
        this.faces = blob.faces.data;
        this.rest = a('rest');
        this.target = a('target');
        this.released = a('x_released');
        this.grasped = a('grasped');
        this.fields = { x: a('x'), T: a('T'), Ts: a('Ts'), eps: a('eps'), chi: a('chi') };
        this.q = a('q'); this.grippers = a('grippers'); this.nozzle = a('nozzle'); this.focal = a('focal');
        this.d = a('d'); this.gunOn = a('gun_on'); this.active = a('active'); this.wrench = a('wrench'); this.power = a('power');
        this.log = { t: Array.from(a('log_t')), phase: Array.from(a('log_phase')) };
        for (const name of Object.keys(blob)) {
            if (name.startsWith('log_') && name !== 'log_t' && name !== 'log_phase') {
                this.log[name.slice(4)] = Array.from(blob[name].data, (v) => (v === -1 ? NaN : v));
            }
        }
        this.tEnd = this.t[this.frames - 1];
        this.phaseStart = PHASES.map((_, k) => {
            const i = this.phase.findIndex((p) => p === k);
            return i < 0 ? null : this.t[i];
        });
    }

    // index i and weight w with t_i <= t <= t_{i+1}
    locate(time) {
        const t = this.t;
        if (time <= t[0]) return [0, 0];
        if (time >= t[this.frames - 1]) return [this.frames - 2, 1];
        let lo = 0, hi = this.frames - 1;
        while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (t[mid] <= time) lo = mid; else hi = mid; }
        return [lo, (time - t[lo]) / Math.max(t[lo + 1] - t[lo], 1e-9)];
    }

    // interpolated values of a frame array with `size` values per frame, written into out
    sample(array, size, time, out = new Float32Array(size)) {
        const [i, w] = this.locate(time), a = i * size, b = (i + 1) * size;
        for (let j = 0; j < size; j++) out[j] = array[a + j] * (1 - w) + array[b + j] * w;
        return out;
    }

    field(name, time, out) {
        const size = name === 'x' ? 3 * this.n : this.n;
        return this.sample(this.fields[name], size, time, out);
    }

    // the state of the cell at a time: robots, grippers, gun
    state(time) {
        const [i, w] = this.locate(time), near = w < 0.5 ? i : i + 1;
        return {
            q: this.sample(this.q, 18, time),
            grippers: this.sample(this.grippers, 24, time),
            nozzle: this.sample(this.nozzle, 12, time),
            focal: this.sample(this.focal, 3, time),
            d: this.sample(this.d, 1, time)[0],
            power: this.sample(this.power, 1, time)[0],
            gunOn: this.gunOn[near] > 0.5,
            active: [this.active[2 * near] > 0.5, this.active[2 * near + 1] > 0.5],
            phase: this.phase[near],
        };
    }

    // value of a log series at a time (linear interpolation)
    logAt(name, time) {
        const t = this.log.t, y = this.log[name];
        if (!y) return NaN;
        if (time <= t[0]) return y[0];
        let lo = 0, hi = t.length - 1;
        if (time >= t[hi]) return y[hi];
        while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (t[mid] <= time) lo = mid; else hi = mid; }
        const w = (time - t[lo]) / Math.max(t[hi] - t[lo], 1e-9);
        return y[lo] * (1 - w) + y[hi] * w;
    }

    phaseAt(time) { return PHASES[this.phase[this.locate(time)[0]]]; }
}
