// Common start of every page: player frame, theme, music, citation, navigation, maths.
import { sandboxed } from './bridge.js';
import { citeDialog } from './cite.js';
import { enterPlayer, syncPlayer } from './frame.js';
import { renderMath } from './math.js';
import { initMusic } from './music.js';
import { initTheme, toggleTheme } from './theme.js';

// A host that serves the pages in a sandboxed origin (e.g., anonymous.4open.science)
// blocks downloads; there, the links to files open them in a new tab instead.
function openDownloadsInTabs() {
    for (const link of document.querySelectorAll('a[download]')) {
        link.removeAttribute('download');
        link.target = '_blank';
        link.rel = 'noopener';
        link.textContent = link.textContent.replace(/^Download/, 'Open');
    }
}

// On a sandboxed host the pages run without player.html and without storage: a link
// to another page carries the theme and the music that is playing (?theme=, ?music=).
function carryStateInLinks(music) {
    document.addEventListener('click', (event) => {
        const link = event.target.closest?.('a[href]');
        const match = link && /^(index|cycle|method|analysis)\.html(\?[^#]*)?(#.*)?$/.exec(link.getAttribute('href'));
        if (!match) return;
        const params = new URLSearchParams(match[2] || '');
        params.set('theme', document.documentElement.dataset.theme);
        if (music?.on) params.set('music', `${music.position.track}-${music.position.time.toFixed(1)}`);
        else params.delete('music');
        link.setAttribute('href', `${match[1]}.html?${params}${match[3] || ''}`);
    }, true);
}

export async function initPage() {
    if (enterPlayer()) await new Promise(() => {});        // reloading inside player.html
    syncPlayer();
    initTheme();
    document.getElementById('themeButton')?.addEventListener('click', toggleTheme);
    const music = initMusic(document.getElementById('musicButton'));
    for (const el of document.querySelectorAll('[data-cite]')) el.addEventListener('click', () => citeDialog());
    const page = location.pathname.split('/').pop() || 'index.html';
    for (const link of document.querySelectorAll('.topbar-nav a')) {
        if (link.getAttribute('href') === page) link.setAttribute('aria-current', 'page');
    }
    if (sandboxed()) {
        openDownloadsInTabs();
        carryStateInLinks(music);
    }
    renderMath(document);
}

let data = null;
// The materials, the catalogue of the simulation runs with their metrics, and the previews
// (docs/data/site.json, written by examples/export_web_data.py). The built pages contain
// them as window.THERMO_DATA (tools/build_web.py); a fetch, which fails on sandboxed
// hosts and on file:// addresses, is only the fallback.
export async function loadData() {
    if (!data) data = window.THERMO_DATA || await (await fetch('data/site.json')).json();
    return data;
}

// Large binary data (the frames of a run, the robot meshes) are classic scripts in docs/data
// that set window.THERMO_BLOBS[name] to a base64 string of a gzip-compressed container. A
// <script> element loads on file:// addresses and on sandboxed hosts, where fetch() fails.
const pending = {};
export function loadBlob(name) {
    if (!pending[name]) {
        pending[name] = new Promise((resolve, reject) => {
            const done = () => (window.THERMO_BLOBS?.[name] ? resolve(decodeBlob(window.THERMO_BLOBS[name])) : reject(new Error(name)));
            if (window.THERMO_BLOBS?.[name]) { done(); return; }
            const script = document.createElement('script');
            script.src = `data/${name}.js`;
            script.onload = done;
            script.onerror = () => { delete pending[name]; reject(new Error(`data/${name}.js`)); };
            document.head.append(script);
        });
    }
    return pending[name];
}

// Container: uint32 length of a JSON header, the header, padding to 8 bytes, the arrays. The
// header lists {name, dtype, shape, offset, scale, add, delta}: an array is stored as integers
// (value = add + scale * stored), and with delta = true as differences along its first axis.
const TYPES = { u8: Uint8Array, i8: Int8Array, u16: Uint16Array, i16: Int16Array, i32: Int32Array, u32: Uint32Array, f32: Float32Array };
async function decodeBlob(base64) {
    const binary = atob(base64), raw = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) raw[i] = binary.charCodeAt(i);
    const stream = new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip'));
    const buffer = await new Response(stream).arrayBuffer();
    const view = new DataView(buffer), length = view.getUint32(0, true);
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
    const base = Math.ceil((4 + length) / 8) * 8, out = { meta: header.meta };
    for (const a of header.arrays) {
        const Type = TYPES[a.dtype], count = a.shape.reduce((p, n) => p * n, 1);
        const stored = new Type(buffer.slice(base + a.offset, base + a.offset + count * Type.BYTES_PER_ELEMENT));
        if (a.dtype === 'f32' && !a.delta && a.scale === undefined) { out[a.name] = { data: stored, shape: a.shape }; continue; }
        const values = new Float32Array(count), scale = a.scale ?? 1, add = a.add ?? 0;
        if (a.delta) {
            const row = count / a.shape[0], acc = new Float64Array(row);
            for (let r = 0; r < a.shape[0]; r++) for (let j = 0; j < row; j++) {
                acc[j] += stored[r * row + j];
                values[r * row + j] = add + scale * acc[j];
            }
        } else {
            for (let i = 0; i < count; i++) values[i] = add + scale * stored[i];
        }
        out[a.name] = { data: values, shape: a.shape };
    }
    return out;
}
