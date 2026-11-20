// 3D view of the robotic cell (three.js), as in the videos and Fig. 1 of the paper: the three UR10s with their
// visual meshes posed by the URDF kinematics (thermoshape/meshes.py), the Robotiq 2F-85 grippers, the heat gun
// and its jet, the RGB-D and thermal camera head, and the sheet coloured by a field (temperature, temperature target,
// temperature error, strain demand, degradation), with the target shape (dashed blue), the outline of the heated
// band (green) and the feature points. The scene follows a Run (lib/runs.js) at any time.
import * as THREE from '../../vendor/three/three.module.min.js';
import { OrbitControls } from '../../vendor/three/OrbitControls.js';
import { palette } from './theme.js';

const UP = new THREE.Vector3(0, 1, 0);

// row-major 4x4 (nested arrays) -> THREE.Matrix4
const M4 = (A) => new THREE.Matrix4().set(...A[0], ...A[1], ...A[2], ...A[3]);
// 3x4 row-major flat (12 values at offset) -> THREE.Matrix4
function M34(a, o = 0, out = new THREE.Matrix4()) {
    return out.set(a[o], a[o + 1], a[o + 2], a[o + 3], a[o + 4], a[o + 5], a[o + 6], a[o + 7], a[o + 8], a[o + 9], a[o + 10], a[o + 11], 0, 0, 0, 1);
}
const rotAxis = (axis, angle) => new THREE.Matrix4().makeRotationAxis(new THREE.Vector3(...axis).normalize(), angle);
const rotZ = (angle) => new THREE.Matrix4().makeRotationZ(angle);

function cylinderMatrix(a, b, radius, out = new THREE.Matrix4()) {
    const dir = new THREE.Vector3().subVectors(b, a), len = dir.length();
    if (len < 1e-9) return out.makeScale(1e-6, 1e-6, 1e-6);
    const q = new THREE.Quaternion().setFromUnitVectors(UP, dir.clone().divideScalar(len));
    return out.compose(a.clone().addScaledVector(dir, 0.5), q, new THREE.Vector3(radius, len, radius));
}

// Thick polylines as instanced cylinders (WebGL lines are one pixel wide).
class Tubes {
    constructor(scene, color, radius, capacity = 600, opts = {}) {
        this.material = new THREE.MeshLambertMaterial({ color: new THREE.Color(color), ...opts });
        this.mesh = new THREE.InstancedMesh(new THREE.CylinderGeometry(1, 1, 1, 8, 1, true), this.material, capacity);
        this.mesh.frustumCulled = false;
        this.mesh.count = 0;
        this.radius = radius;
        this.capacity = capacity;
        scene.add(this.mesh);
        this.m = new THREE.Matrix4();
        this.a = new THREE.Vector3(); this.b = new THREE.Vector3();
    }

    // segments: flat array [ax, ay, az, bx, by, bz, ...]; dash: draw every other piece of length `dash`
    set(segments, dash = 0) {
        let n = 0;
        for (let k = 0; k + 5 < segments.length && n < this.capacity; k += 6) {
            this.a.set(segments[k], segments[k + 1], segments[k + 2]);
            this.b.set(segments[k + 3], segments[k + 4], segments[k + 5]);
            if (dash > 0) {
                const len = this.a.distanceTo(this.b), pieces = Math.max(1, Math.round(len / dash));
                for (let j = 0; j < pieces && n < this.capacity; j += 2) {
                    const p = this.a.clone().lerp(this.b, j / pieces), q = this.a.clone().lerp(this.b, Math.min(1, (j + 1) / pieces));
                    this.mesh.setMatrixAt(n++, cylinderMatrix(p, q, this.radius, this.m));
                }
            } else {
                this.mesh.setMatrixAt(n++, cylinderMatrix(this.a, this.b, this.radius, this.m));
            }
        }
        this.mesh.count = n;
        this.mesh.instanceMatrix.needsUpdate = true;
    }
}

// boundary edges of a triangle mesh, as ordered vertex pairs
function boundaryEdges(faces) {
    const count = new Map();
    for (let f = 0; f < faces.length; f += 3) {
        for (let e = 0; e < 3; e++) {
            const a = faces[f + e], b = faces[f + (e + 1) % 3], key = a < b ? `${a},${b}` : `${b},${a}`;
            count.set(key, (count.get(key) || 0) + 1);
        }
    }
    const out = [];
    for (const [key, c] of count) if (c === 1) out.push(...key.split(',').map(Number));
    return out;
}

export class CellScene {
    constructor(container, cell) {
        this.container = container;
        try {
            this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
        } catch {
            container.append(Object.assign(document.createElement('p'), { className: 'view3d-hint', textContent: 'WebGL is not available in this browser.' }));
            this.failed = true;
            return;
        }
        this.cell = cell;
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
        container.prepend(this.renderer.domElement);
        this.scene = new THREE.Scene();
        this.camera = new THREE.PerspectiveCamera(28, 1, 0.02, 40);
        this.camera.up.set(0, 0, 1);
        this.controls = new OrbitControls(this.camera, this.renderer.domElement);
        this.controls.enableDamping = true;
        this.controls.dampingFactor = 0.12;
        this.scene.add(new THREE.HemisphereLight(0xffffff, 0x5a606a, 1.7));
        const sun = new THREE.DirectionalLight(0xfff6ea, 1.9);
        sun.position.set(-1.6, -2.2, 3.2);
        this.scene.add(sun);
        const fill = new THREE.DirectionalLight(0xe8f0ff, 0.55);
        fill.position.set(2.4, -0.8, 2.0);
        this.scene.add(fill);
        this.unitCyl = new THREE.CylinderGeometry(1, 1, 1, 32);
        this.unitSphere = new THREE.SphereGeometry(1, 18, 12);
        this.layers = { robots: true, target: true, band: true, features: true };
        this.buildRobots();
        this.dirty = true;
        new ResizeObserver(() => this.resize()).observe(container);
        this.controls.addEventListener('change', () => { this.dirty = true; });
        const loop = () => {
            if (this.disposed) return;
            if (this.controls.update() || this.dirty) { this.renderer.render(this.scene, this.camera); this.dirty = false; }
            requestAnimationFrame(loop);
        };
        requestAnimationFrame(loop);
    }

    resize() {
        if (this.failed) return;
        const w = this.container.clientWidth, h = this.container.clientHeight;
        if (!w || !h) return;
        this.renderer.setSize(w, h, false);
        this.camera.aspect = w / h;
        this.camera.updateProjectionMatrix();
        this.dirty = true;
    }

    // ------------------------------------------------------------------ robots, tools, sensors
    geometry(part) {
        const blob = this.cell, v = blob[part.v].data, f = blob[part.f].data;
        const g = new THREE.BufferGeometry();
        g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(v), 3));
        g.setIndex(new THREE.BufferAttribute(v.length / 3 > 65535 ? Uint32Array.from(f) : Uint16Array.from(f), 1));
        g.computeVertexNormals();
        return g;
    }

    buildRobots() {
        const meta = this.cell.meta;
        this.robotGroup = new THREE.Group();
        this.scene.add(this.robotGroup);
        const byPart = {};
        for (const p of meta.parts) (byPart[`${p.robot}/${p.name}`] ||= []).push(p);
        const meshFor = (p, dark) => {
            const c = p.color, kind = c[2] > c[0] + 0.12 ? 'cap' : (Math.max(...c) < 0.3 ? 'motor' : 'link');
            const color = new THREE.Color(...c.map((x) => Math.min(1, x * (kind === 'link' ? 1.12 : 1) + (dark ? 0.04 : 0))));
            const mat = new THREE.MeshPhongMaterial({ color, shininess: kind === 'cap' ? 45 : 28, specular: 0x333333 });
            const mesh = new THREE.Mesh(this.geometry(p), mat);
            mesh.matrixAutoUpdate = false;
            this.robotGroup.add(mesh);
            return mesh;
        };
        this.arms = [0, 1, 2].map(() => {
            const links = {};
            for (const name of meta.ur10.links) links[name] = byPart[`ur10/${name}`].map((p) => meshFor(p));
            return links;
        });
        this.grippers = [0, 1].map(() => {
            const parts = {};
            for (const p of meta.parts.filter((x) => x.robot === 'robotiq_2f_85')) (parts[p.name] ||= []).push(meshFor(p, true));
            return parts;
        });
        this.joints = meta.ur10.joints.map(M4);
        this.visual = Object.fromEntries(Object.entries(meta.ur10.visual).map(([k, v]) => [k, M4(v)]));
        const R = meta.robotiq;
        this.rq = Object.fromEntries(['adapter', 'lk', 'rk', 'lf', 'rf', 'lik', 'rik', 'lft', 'rft'].map((k) => [k, M4(R[k])]));
        this.rqAxis = R.axis;
        // pedestals
        const pedMat = new THREE.MeshLambertMaterial({ color: 0xb3b9c0 }), plateMat = new THREE.MeshPhongMaterial({ color: 0xcdd2d8, shininess: 50 });
        this.pedestals = [0, 1, 2].map(() => {
            const a = new THREE.Mesh(this.unitCyl, pedMat), b = new THREE.Mesh(this.unitCyl, plateMat);
            a.matrixAutoUpdate = false; b.matrixAutoUpdate = false;
            this.robotGroup.add(a, b);
            return [a, b];
        });
        // heat gun: tip, barrel, body, rear, handle; jet cone
        const metal = new THREE.MeshPhongMaterial({ color: 0x9aa3ab, shininess: 70, specular: 0x777777 });
        const red = new THREE.MeshPhongMaterial({ color: 0xc4482f, shininess: 40 }), dark = new THREE.MeshLambertMaterial({ color: 0x23272c });
        this.gun = {
            tip: new THREE.Mesh(this.unitCyl, metal), barrel: new THREE.Mesh(this.unitCyl, metal),
            body: new THREE.Mesh(this.unitCyl, red), rear: new THREE.Mesh(this.unitCyl, dark),
            handle: new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), dark),
        };
        for (const m of Object.values(this.gun)) { m.matrixAutoUpdate = false; this.robotGroup.add(m); }
        const cone = new THREE.ConeGeometry(1, 1, 40, 1, true);
        cone.translate(0, -0.5, 0);                     // apex at the origin, base at y = -1
        this.jet = new THREE.Mesh(cone, new THREE.MeshBasicMaterial({ color: 0xff9a3c, transparent: true, opacity: 0.2, depthWrite: false, side: THREE.DoubleSide }));
        this.jet.matrixAutoUpdate = false;
        this.scene.add(this.jet);
        this.focalDot = new THREE.Mesh(this.unitSphere, new THREE.MeshBasicMaterial({ color: 0xff7a1a }));
        this.focalDot.scale.setScalar(0.0035);
        this.scene.add(this.focalDot);
        // camera head (RGB-D and thermal cameras), drawn without its mast as in Fig. 1
        this.head = new THREE.Group();
        const box = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.05, 0.05), new THREE.MeshLambertMaterial({ color: 0x2b3036 }));
        this.head.add(box);
        for (const [dx, r, c] of [[-0.045, 0.012, 0x14181c], [0, 0.008, 0x14181c], [0.05, 0.016, 0x6b5d3f]]) {
            const lens = new THREE.Mesh(this.unitCyl, new THREE.MeshPhongMaterial({ color: c, shininess: 80 }));
            lens.scale.set(r, 0.012, r);
            lens.rotation.x = Math.PI / 2;
            lens.position.set(dx, 0, 0.028);
            this.head.add(lens);
        }
        this.robotGroup.add(this.head);
    }

    poseArm(k, base, q) {
        const links = this.arms[k], names = this.cell.meta.ur10.links;
        let T = base.clone();
        const place = (name, F) => { const P = F.clone().multiply(this.visual[name]); for (const m of links[name]) m.matrix.copy(P); };
        place('base', T);
        for (let i = 0; i < 6; i++) {
            T = T.clone().multiply(this.joints[i]).multiply(rotZ(q[i]));
            place(names[i + 1], T);
        }
        const o = new THREE.Vector3().setFromMatrixPosition(base), floor = this.run.meta.floor;
        const [ped, plate] = this.pedestals[k];
        cylinderMatrix(new THREE.Vector3(o.x, o.y, floor), new THREE.Vector3(o.x, o.y, o.z - 0.012), 0.095, ped.matrix);
        cylinderMatrix(new THREE.Vector3(o.x, o.y, o.z - 0.012), o, 0.13, plate.matrix);
    }

    poseGripper(g, tcp, theta) {
        const parts = this.grippers[g], rq = this.rq, y = this.rqAxis;
        const mount = tcp.clone().multiply(new THREE.Matrix4().makeTranslation(0, 0, -this.run.meta.tcp_length));
        const B = mount.clone().multiply(rq.adapter);
        const lk = B.clone().multiply(rq.lk).multiply(rotAxis(y, theta)), rk = B.clone().multiply(rq.rk).multiply(rotAxis(y, -theta));
        const lf = lk.clone().multiply(rq.lf), rf = rk.clone().multiply(rq.rf);
        const P = {
            ur_to_robotiq_adapter: mount, robotiq_base: B, left_knuckle: lk, right_knuckle: rk, left_finger: lf, right_finger: rf,
            left_inner_knuckle: B.clone().multiply(rq.lik).multiply(rotAxis(y, theta)),
            right_inner_knuckle: B.clone().multiply(rq.rik).multiply(rotAxis(y, -theta)),
            left_finger_tip: lf.clone().multiply(rq.lft).multiply(rotAxis(y, -theta)),
            right_finger_tip: rf.clone().multiply(rq.rft).multiply(rotAxis(y, theta)),
        };
        for (const [name, meshes] of Object.entries(parts)) for (const m of meshes) m.matrix.copy(P[name]);
    }

    poseGun(N, focal, d, power, on) {
        const h = this.run.meta.heater, cols = new THREE.Matrix4();
        const x = new THREE.Vector3(N[0], N[4], N[8]), z = new THREE.Vector3(N[2], N[6], N[10]), p = new THREE.Vector3(N[3], N[7], N[11]);
        const at = (s) => p.clone().addScaledVector(z, -s);
        cylinderMatrix(at(0.035), p, 0.011, this.gun.tip.matrix);
        cylinderMatrix(at(0.11), at(0.035), 0.019, this.gun.barrel.matrix);
        cylinderMatrix(at(0.30), at(0.11), 0.036, this.gun.body.matrix);
        cylinderMatrix(at(0.33), at(0.30), 0.034, this.gun.rear.matrix);
        const yv = new THREE.Vector3().crossVectors(z, x);
        cols.makeBasis(x, yv, z).scale(new THREE.Vector3(0.11, 0.032, 0.045));
        cols.setPosition(at(0.24).addScaledVector(x, -0.075));
        this.gun.handle.matrix.copy(cols);
        const f = new THREE.Vector3(...focal), L = f.distanceTo(p);
        const ratio = Math.min(1, Math.max(0, (d - h.d_min) / (h.d_max - h.d_min)));
        const sigma = h.sigma_min + (h.sigma_max - h.sigma_min) * ratio;
        const share = (h.eta_max + (h.eta_min - h.eta_max) * ratio) / h.eta_max;
        const visible = on && L > 1e-3 && share > 0.02;
        this.jet.visible = visible;
        this.focalDot.visible = visible;
        if (visible) {
            const dir = f.clone().sub(p).divideScalar(L);
            const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, -1, 0), dir);
            this.jet.matrix.compose(p, q, new THREE.Vector3(1.6 * sigma, L, 1.6 * sigma));
            this.jet.material.opacity = Math.min(0.45, 0.08 + 0.3 * share);
            this.focalDot.position.copy(f);
        }
    }

    // ------------------------------------------------------------------ the run
    setRun(run) {
        if (this.failed) return;
        const first = !this.run;
        this.run = run;
        this.clearSheet();
        const c = run.meta.centre;
        this.origin = new THREE.Vector3(...c);
        const n = run.n;
        // sheet
        const g = new THREE.BufferGeometry();
        this.sheetPos = new Float32Array(3 * n);
        this.sheetCol = new Float32Array(3 * n);
        g.setAttribute('position', new THREE.BufferAttribute(this.sheetPos, 3));
        g.setAttribute('color', new THREE.BufferAttribute(this.sheetCol, 3));
        g.setIndex(new THREE.BufferAttribute(Uint32Array.from(run.faces), 1));
        this.sheet = new THREE.Mesh(g, new THREE.MeshPhongMaterial({ vertexColors: true, side: THREE.DoubleSide, shininess: 30, specular: 0x222222 }));
        this.sheet.frustumCulled = false;
        this.scene.add(this.sheet);
        this.edges = boundaryEdges(run.faces);
        const p = palette();
        this.outline = new Tubes(this.scene, '#4b5563', 0.0011, this.edges.length / 2 + 4);
        this.targetTubes = new Tubes(this.scene, p.target, 0.0012, 2 * this.edges.length + 4);
        this.bandTubes = new Tubes(this.scene, '#0f9d8f', 0.0015, 900);
        // target ghost
        const tg = new THREE.BufferGeometry(), tp = new Float32Array(3 * n);
        for (let i = 0; i < 3 * n; i++) tp[i] = run.target[i] + c[i % 3];
        tg.setAttribute('position', new THREE.BufferAttribute(tp, 3));
        tg.setIndex(new THREE.BufferAttribute(Uint32Array.from(run.faces), 1));
        tg.computeVertexNormals();
        this.ghost = new THREE.Mesh(tg, new THREE.MeshBasicMaterial({ color: new THREE.Color(p.target), transparent: true, opacity: 0.1, depthWrite: false, side: THREE.DoubleSide }));
        this.scene.add(this.ghost);
        const seg = [];
        for (let k = 0; k < this.edges.length; k += 2) {
            const a = this.edges[k], b = this.edges[k + 1];
            seg.push(tp[3 * a], tp[3 * a + 1], tp[3 * a + 2], tp[3 * b], tp[3 * b + 1], tp[3 * b + 2]);
        }
        this.targetTubes.set(seg, 0.006);
        // feature points
        const feats = run.meta.features;
        this.featMesh = new THREE.InstancedMesh(this.unitSphere, new THREE.MeshPhongMaterial({ color: 0xffffff, shininess: 40 }), feats.length);
        this.featMesh.frustumCulled = false;
        this.scene.add(this.featMesh);
        // floor
        if (!this.floor) {
            const size = 6, tex = document.createElement('canvas');
            tex.width = tex.height = 256;
            const ctx = tex.getContext('2d');
            for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) { ctx.fillStyle = (i + j) % 2 ? '#d1d6dc' : '#d9dde2'; ctx.fillRect(32 * i, 32 * j, 32, 32); }
            const texture = new THREE.CanvasTexture(tex);
            texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
            texture.repeat.set(size / 2, size / 2);
            this.floor = new THREE.Mesh(new THREE.PlaneGeometry(size, size), new THREE.MeshLambertMaterial({ map: texture }));
            this.scene.add(this.floor);
        }
        this.floor.position.set(c[0], c[1], run.meta.floor);
        this.bases = run.meta.bases.map(M4);
        // camera head above the front right, looking at the sheet
        const pos = new THREE.Vector3(c[0] + 0.3, c[1] - 0.36, c[2] + 0.62);
        const look = new THREE.Matrix4().lookAt(pos, this.origin, new THREE.Vector3(1, 0, 0));
        this.head.quaternion.setFromRotationMatrix(look);
        this.head.rotateX(Math.PI);                 // lenses (+z of the box) toward the sheet
        this.head.position.copy(pos);
        this.applyLayers();
        if (first) this.frameView('close');
        this.dirty = true;
    }

    clearSheet() {
        for (const key of ['sheet', 'ghost', 'featMesh']) if (this[key]) { this.scene.remove(this[key]); this[key].geometry?.dispose?.(); this[key] = null; }
        for (const key of ['outline', 'targetTubes', 'bandTubes']) if (this[key]) { this.scene.remove(this[key].mesh); this[key] = null; }
    }

    // colorFn(i) -> [r, g, b] for node i (field values are prepared by the page); band: T* (or null) for the outline
    update(time, colorFn, bandLevel) {
        if (this.failed || !this.run) return;
        const run = this.run, c = run.meta.centre, n = run.n;
        const x = run.field('x', time, this.xBuf || (this.xBuf = new Float32Array(3 * n)));
        if (this.xBuf.length !== 3 * n) this.xBuf = new Float32Array(3 * n);
        for (let i = 0; i < n; i++) {
            this.sheetPos[3 * i] = x[3 * i] + c[0];
            this.sheetPos[3 * i + 1] = x[3 * i + 1] + c[1];
            this.sheetPos[3 * i + 2] = x[3 * i + 2] + c[2];
            const rgb = colorFn(i);
            this.sheetCol[3 * i] = rgb[0]; this.sheetCol[3 * i + 1] = rgb[1]; this.sheetCol[3 * i + 2] = rgb[2];
        }
        const g = this.sheet.geometry;
        g.attributes.position.needsUpdate = true;
        g.attributes.color.needsUpdate = true;
        g.computeVertexNormals();
        // outline of the sheet
        const P = this.sheetPos, seg = [];
        for (let k = 0; k < this.edges.length; k += 2) {
            const a = this.edges[k], b = this.edges[k + 1];
            seg.push(P[3 * a], P[3 * a + 1], P[3 * a + 2], P[3 * b], P[3 * b + 1], P[3 * b + 2]);
        }
        this.outline.set(seg);
        // heated band: iso-line of T* at the level, lifted along the normals
        if (bandLevel) this.bandTubes.set(this.isoline(bandLevel.values, bandLevel.level));
        else this.bandTubes.set([]);
        // features
        const m = new THREE.Matrix4();
        run.meta.features.forEach((i, k) => {
            m.makeScale(0.0024, 0.0024, 0.0024).setPosition(P[3 * i], P[3 * i + 1], P[3 * i + 2]);
            this.featMesh.setMatrixAt(k, m);
        });
        this.featMesh.instanceMatrix.needsUpdate = true;
        // robots
        const s = run.state(time);
        for (let k = 0; k < 3; k++) this.poseArm(k, this.bases[k], s.q.subarray(6 * k, 6 * k + 6));
        for (let gi = 0; gi < 2; gi++) {
            this.poseGripper(gi, M34(s.grippers, 12 * gi), s.active[gi] ? run.meta.theta_closed : run.meta.theta_open);
        }
        this.poseGun(s.nozzle, s.focal, s.d, s.power, s.gunOn);
        this.dirty = true;
        return s;
    }

    // marching triangles: segments where `values` crosses `level`, on the current sheet, offset along the normal
    isoline(values, level) {
        const F = this.run.faces, P = this.sheetPos, N = this.sheet.geometry.attributes.normal?.array, out = [];
        const lift = 0.0016;
        const point = (a, b) => {
            const w = (level - values[a]) / (values[b] - values[a]);
            const r = [];
            for (let j = 0; j < 3; j++) {
                const v = P[3 * a + j] + (P[3 * b + j] - P[3 * a + j]) * w;
                const nrm = N ? N[3 * a + j] + (N[3 * b + j] - N[3 * a + j]) * w : 0;
                r.push(v + lift * nrm);
            }
            return r;
        };
        for (let f = 0; f < F.length; f += 3) {
            const v = [F[f], F[f + 1], F[f + 2]], above = v.map((i) => values[i] > level);
            const k = above.filter(Boolean).length;
            if (k === 0 || k === 3) continue;
            const pts = [];
            for (let e = 0; e < 3; e++) {
                const a = v[e], b = v[(e + 1) % 3];
                if (above[e] !== above[(e + 1) % 3]) pts.push(point(a, b));
            }
            if (pts.length === 2) out.push(...pts[0], ...pts[1]);
        }
        return out;
    }

    setLayer(name, on) { this.layers[name] = on; this.applyLayers(); }

    applyLayers() {
        if (this.failed) return;
        this.robotGroup.visible = this.layers.robots;
        if (this.ghost) this.ghost.visible = this.layers.target;
        if (this.targetTubes) this.targetTubes.mesh.visible = this.layers.target;
        if (this.bandTubes) this.bandTubes.mesh.visible = this.layers.band;
        if (this.featMesh) this.featMesh.visible = this.layers.features;
        this.dirty = true;
    }

    // 'close': the sheet and the tools; 'cell': the three arms
    frameView(kind = 'close') {
        if (this.failed || !this.origin) return;
        const c = this.origin;
        if (kind === 'cell') {
            this.camera.position.set(c.x + 0.35, c.y - 2.6, c.z + 1.25);
            this.controls.target.set(c.x, c.y, c.z - 0.05);
        } else if (kind === 'top') {
            this.camera.position.set(c.x + 0.001, c.y - 0.05, c.z + 0.95);
            this.controls.target.set(c.x, c.y, c.z);
        } else {
            // as the close-up of the videos: azimuth 15 deg from the front, elevation 55 deg, 0.62 m
            this.camera.position.set(c.x + 0.092, c.y - 0.344, c.z + 0.528);
            this.controls.target.set(c.x, c.y, c.z + 0.01);
        }
        this.controls.update();
        this.dirty = true;
    }

    refreshTheme() {
        if (this.failed) return;
        const p = palette();
        this.scene.background = new THREE.Color(p.scene);
        if (this.targetTubes) this.targetTubes.material.color.set(p.target);
        if (this.ghost) this.ghost.material.color.set(p.target);
        if (this.floor) this.floor.material.color.set(p.dark ? 0x6c727a : 0xffffff);
        this.dirty = true;
    }

    snapshot() { return this.failed ? null : this.renderer.domElement; }
}
