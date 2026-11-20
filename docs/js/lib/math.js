// Equations with KaTeX (vendored, offline), in the notation of the paper: the macros of
// figures/macros.tex, copied by examples/export_web_data.py (a macro with an argument uses #1).

export const MACROS = {
    '\\R': '\\mathbb{R}',
    '\\SE': '\\mathrm{SE}(3)',
    '\\T': '\\mathsf{T}',
    '\\I': 'I',
    '\\vx': '\\bm{x}',
    '\\vp': '\\bm{p}',
    '\\vn': '\\bm{n}',
    '\\vr': '\\bm{r}',
    '\\vs': '\\bm{s}',
    '\\vu': '\\bm{u}',
    '\\vv': '\\bm{v}',
    '\\vw': '\\bm{w}',
    '\\vf': '\\bm{f}',
    '\\vm': '\\bm{m}',
    '\\vc': '\\bm{c}',
    '\\vd': '\\bm{d}',
    '\\vy': '\\bm{y}',
    '\\vz': '\\bm{z}',
    '\\ve': '\\bm{e}',
    '\\vk': '\\bm{k}',
    '\\vq': '\\bm{q}',
    '\\vomega': '\\bm{\\omega}',
    '\\vtau': '\\bm{\\tau}',
    '\\vphi': '\\bm{\\varphi}',
    '\\X': 'X',
    '\\Y': 'Y',
    '\\mJ': 'J',
    '\\Jhat': '\\widehat{J}',
    '\\Jtil': '\\widetilde{J}',
    '\\dhat': '\\hat{\\bm{d}}',
    '\\Ts': 'T^{\\star}',
    '\\Tamb': 'T_{\\mathrm{amb}}',
    '\\Tf': 'T_{\\mathrm f}',
    '\\Tc': 'T_{\\mathrm c}',
    '\\Tlo': 'T_{\\mathrm{lo}}',
    '\\Thi': 'T_{\\mathrm{hi}}',
    '\\Tg': 'T_{\\mathrm g}',
    '\\ROI': '\\Omega_{\\mathrm{ROI}}',
    '\\OF': '\\Omega_{\\mathrm F}',
    '\\OFd': '\\Omega_{\\mathrm{FD}}',
    '\\ebar': '\\bar e',
    '\\ess': '\\bar e_{\\mathrm{ss}}',
    '\\dlb': 'd_{\\mathrm{lb}}',
    '\\dmin': 'd_{\\min}',
    '\\dmax': 'd_{\\max}',
    '\\emax': 'e_{\\max}',
    '\\qin': 'q_{\\mathrm{in}}',
    '\\E': '\\mathcal{E}',
    '\\dP': 'd_{\\mathcal{P}}',
    '\\eps': '\\varepsilon',
    '\\mbar': '\\bar m',
    '\\fbar': '\\bar f',
    '\\sat': '\\operatorname{sat}',
    '\\norm': '\\lVert #1 \\rVert',
};

export function tex(source, display = false) {
    return window.katex.renderToString(source, {
        displayMode: display, macros: { ...MACROS }, throwOnError: false, strict: 'ignore',
    });
}

// Render every <span class="tex"> (inline) and <div class="tex-block"> (display) below root, once.
export function renderMath(root = document) {
    for (const el of root.querySelectorAll('.tex, .tex-block')) {
        if (el.dataset.rendered) continue;
        const ref = el.dataset.eq ? `<span class="eq-ref">(${el.dataset.eq})</span>` : '';
        el.innerHTML = tex(el.textContent, el.classList.contains('tex-block')) + ref;
        el.dataset.rendered = '1';
    }
}
