// Colour maps of the pages, as in the paper figures and videos.
//   sheetMap(m)   temperature on the sheet (thermoshape/render.py sheet_cmap, with the steel-blue cold sheet
//                 of the paper renders): ambient -> T_g -> process window -> above the window
//   errorMap      T* - T, RdBu (red: overheated, blue: deficit), symmetric
//   demandMap     strain demand, white to violet
//   chiMap        degradation / crystallization, white to dark brown

const hexRgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);

// stops: [[position in [0, 1], '#rrggbb'], ...] -> f(u) = [r, g, b] in [0, 1]
export function ramp(stops) {
    const s = stops.map(([p, c]) => [p, hexRgb(c)]);
    return (u) => {
        if (!(u > s[0][0])) return s[0][1];
        for (let i = 1; i < s.length; i++) {
            if (u <= s[i][0]) {
                const [p0, c0] = s[i - 1], [p1, c1] = s[i], w = (u - p0) / Math.max(p1 - p0, 1e-9);
                return [c0[0] + (c1[0] - c0[0]) * w, c0[1] + (c1[1] - c0[1]) * w, c0[2] + (c1[2] - c0[2]) * w];
            }
        }
        return s[s.length - 1][1];
    };
}

export const SHEET = { cold: '#8fa7c0', mid: '#c9c3b6' };

// m: {T_amb, T_g, T_lo, T_f, T_hi}; returns {fn(T) -> rgb, lo, hi, stops} on [T_amb, T_hi + 20]
export function sheetMap(m) {
    const lo = m.T_amb, hi = m.T_hi + 20, pos = (T) => Math.min(1, Math.max(0, (T - lo) / (hi - lo)));
    const raw = [[0, SHEET.cold], [pos(0.5 * (m.T_amb + m.T_g)), SHEET.mid], [pos(m.T_g), '#f6c27c'], [pos(m.T_lo), '#f08a4b'],
        [pos(m.T_f), '#d9472b'], [pos(m.T_hi), '#9b1c20'], [1, '#5b0a1e']];
    const stops = [];
    for (const [p, c] of raw) if (!stops.length || p > stops[stops.length - 1][0] + 1e-6) stops.push([p, c]);
    stops[stops.length - 1][0] = 1;
    const f = ramp(stops);
    return { fn: (T) => f(pos(T)), lo, hi, stops };
}

const RDBU = ramp([[0, '#053061'], [0.15, '#2166ac'], [0.3, '#4393c3'], [0.42, '#92c5de'], [0.5, '#f7f7f7'],
    [0.58, '#f4a582'], [0.7, '#d6604d'], [0.85, '#b2182b'], [1, '#67001f']]);
// e = T* - T: positive (deficit) blue, negative (overheated) red, as in Fig. 2 of the paper
export function errorMap(range) {
    return { fn: (e) => RDBU(0.5 - 0.5 * Math.max(-1, Math.min(1, e / range))), lo: -range, hi: range,
        stops: [[0, '#67001f'], [0.15, '#b2182b'], [0.3, '#d6604d'], [0.42, '#f4a582'], [0.5, '#f7f7f7'], [0.58, '#92c5de'],
            [0.7, '#4393c3'], [0.85, '#2166ac'], [1, '#053061']] };
}

const DEMAND = [[0, '#f4f2fb'], [0.25, '#d8cdf3'], [0.5, '#a98be6'], [0.75, '#7c3aed'], [1, '#3b0f8c']];
export function demandMap(max) {
    const f = ramp(DEMAND);
    return { fn: (v) => f(Math.max(0, v) / max), lo: 0, hi: max, stops: DEMAND };
}

const CHI = [[0, '#f6f3ee'], [0.3, '#e0c9a6'], [0.6, '#a7713f'], [1, '#4a2511']];
export function chiMap() {
    const f = ramp(CHI);
    return { fn: (v) => f(Math.max(0, Math.min(1, v))), lo: 0, hi: 1, stops: CHI };
}

export const css = (rgb) => `rgb(${rgb.map((v) => Math.round(255 * v)).join(', ')})`;

// A horizontal colour bar drawn on a canvas (stops of a map).
export function drawBar(canvas, stops) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2), w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext('2d'), g = ctx.createLinearGradient(0, 0, canvas.width, 0);
    for (const [p, c] of stops) g.addColorStop(p, c);
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
}
