"""Triangle meshes of thin sheets over their material domain Omega (rest configuration).

The material (Lagrangian) coordinates X in Omega, a subset of R^2, label the points of
the sheet; the deformed mid-surface is x(X, t) in R^3. Temperature, strain demand,
and the focal point p of the heat source all live on Omega (Sec. III-A).

    rectangle(Lx, Ly, h)        structured grid with alternating diagonals
    polygon(vertices, h)        any outline: boundary samples + triangular lattice, Delaunay
    SheetMesh                   topology (edges, hinges), rest areas, lumped node areas,
                                the cotangent Laplacian, geodesic distances, point location
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from matplotlib.path import Path
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import Delaunay


# ----------------------------------------------------------------------------- generators
def rectangle(Lx: float, Ly: float, h: float, name: str = "strip") -> "SheetMesh":
    """[0, Lx] x [0, Ly] with nodes spaced about h and alternating diagonals (no preferred fold direction)."""
    nx, ny = max(2, int(round(Lx / h)) + 1), max(2, int(round(Ly / h)) + 1)
    xs, ys = np.linspace(0.0, Lx, nx), np.linspace(0.0, Ly, ny)
    X = np.array([[x, y] for y in ys for x in xs])
    idx = lambda i, j: j * nx + i                                    # noqa: E731
    F = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            if (i + j) % 2 == 0:
                F += [(a, b, c), (a, c, d)]
            else:
                F += [(a, b, d), (b, c, d)]
    return SheetMesh(X, np.array(F, dtype=np.int64), name, outline=np.array([[0, 0], [Lx, 0], [Lx, Ly], [0, Ly]], float))


def polygon(vertices, h: float, name: str = "plate") -> "SheetMesh":
    """Mesh of the region bounded by `vertices` (counter-clockwise), with edges of about h."""
    V = np.asarray(vertices, float)
    boundary = []
    for a, b in zip(V, np.roll(V, -1, axis=0)):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / h)))
        boundary += [a + (b - a) * t for t in np.arange(n) / n]
    boundary = np.array(boundary)
    lo, hi = V.min(axis=0), V.max(axis=0)
    dy = h * np.sqrt(3.0) / 2.0
    pts = []
    for r, y in enumerate(np.arange(lo[1], hi[1] + dy, dy)):
        shift = 0.5 * h if r % 2 else 0.0
        pts += [[x, y] for x in np.arange(lo[0] + shift, hi[0] + h, h)]
    pts = np.array(pts)
    path = Path(V)
    inside = path.contains_points(pts)
    pts = pts[inside]
    dist = _distance_to_polyline(pts, np.vstack([V, V[:1]]))
    pts = pts[dist > 0.45 * h]
    P = np.vstack([boundary, pts])
    tri = Delaunay(P).simplices
    centroids = P[tri].mean(axis=1)
    tri = tri[path.contains_points(centroids)]
    # drop slivers on concave corners
    a, b, c = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    tri = tri[area > 0.05 * h * h]
    used = np.unique(tri)
    remap = -np.ones(len(P), int)
    remap[used] = np.arange(len(used))
    return SheetMesh(P[used], remap[tri].astype(np.int64), name, outline=V)


def _distance_to_polyline(P: np.ndarray, poly: np.ndarray) -> np.ndarray:
    d = np.full(len(P), np.inf)
    for a, b in zip(poly[:-1], poly[1:]):
        ab = b - a
        t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-18), 0.0, 1.0)
        d = np.minimum(d, np.linalg.norm(P - (a + t[:, None] * ab), axis=1))
    return d


def L_outline(L: float, W: float, arm: float) -> np.ndarray:
    """An L-shaped plate: a W-wide bar of length L with an `arm`-long perpendicular leg."""
    return np.array([[0, 0], [L, 0], [L, W], [W, W], [W, arm], [0, arm]], float)


def disc_outline(R: float, n: int = 72) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([R + R * np.cos(t), R + R * np.sin(t)])


# ----------------------------------------------------------------------------- the mesh
@dataclass
class SheetMesh:
    X: np.ndarray                        # (n, 2) material coordinates [m]
    F: np.ndarray                        # (m, 3) counter-clockwise triangles
    name: str = "sheet"
    outline: np.ndarray | None = None    # boundary polygon of Omega (for plots)
    edges: np.ndarray = field(init=False)
    hinges: np.ndarray = field(init=False)

    def __post_init__(self):
        self.X = np.asarray(self.X, float)
        self.F = np.asarray(self.F, np.int64)
        P = self.X
        signed = (P[self.F[:, 1], 0] - P[self.F[:, 0], 0]) * (P[self.F[:, 2], 1] - P[self.F[:, 0], 1]) \
            - (P[self.F[:, 1], 1] - P[self.F[:, 0], 1]) * (P[self.F[:, 2], 0] - P[self.F[:, 0], 0])
        flip = signed < 0
        self.F[flip] = self.F[flip][:, [0, 2, 1]]
        self._topology()
        self._rest_quantities()

    # -------------------------------------------------------------- topology
    @property
    def n(self) -> int:
        return len(self.X)

    def _topology(self) -> None:
        opposite = {}
        for f, (a, b, c) in enumerate(self.F):
            opposite[(a, b)] = c
            opposite[(b, c)] = a
            opposite[(c, a)] = b
        edges, hinges = set(), []
        for (a, b), c in opposite.items():
            edges.add((min(a, b), max(a, b)))
            if a < b and (b, a) in opposite:
                hinges.append((a, b, c, opposite[(b, a)]))
        self.edges = np.array(sorted(edges), dtype=np.int64)
        self.hinges = np.array(hinges, dtype=np.int64).reshape(-1, 4)
        boundary_edges = [(a, b) for (a, b) in opposite if (b, a) not in opposite]
        self.boundary = np.unique(np.array(boundary_edges, dtype=np.int64).ravel()) if boundary_edges else np.zeros(0, np.int64)

    def _rest_quantities(self) -> None:
        P, F = self.X, self.F
        a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
        self.tri_area = 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
        self.node_area = np.zeros(self.n)
        for k in range(3):
            np.add.at(self.node_area, F[:, k], self.tri_area / 3.0)
        # rest metric of every triangle, Gbar_f = D_m^T D_m (flat rest state)
        Dm = np.stack([b - a, c - a], axis=2)                  # (m, 2, 2), columns are edges
        self.G_rest = np.einsum("fki,fkj->fij", Dm, Dm)
        # hinges: rest edge length and the width l_e = 2 (A_A + A_B) / (3 |e|) of the hinge strip
        H = self.hinges
        tri_of = {}
        for f, (i, j, k) in enumerate(F):
            for u, v in ((i, j), (j, k), (k, i)):
                tri_of[(u, v)] = f
        fA = np.array([tri_of[(h[0], h[1])] for h in H], dtype=np.int64)
        fB = np.array([tri_of[(h[1], h[0])] for h in H], dtype=np.int64)
        self.hinge_tris = np.column_stack([fA, fB])
        self.hinge_len = np.linalg.norm(P[H[:, 1]] - P[H[:, 0]], axis=1)
        self.hinge_area = self.tri_area[fA] + self.tri_area[fB]
        self.hinge_width = 2.0 * self.hinge_area / (3.0 * self.hinge_len)
        self.mean_edge = float(np.mean(np.linalg.norm(P[self.edges[:, 1]] - P[self.edges[:, 0]], axis=1)))
        self.L = self.cotan_laplacian()
        self.bbox = np.array([P.min(axis=0), P.max(axis=0)])

    def cotan_laplacian(self) -> sp.csr_matrix:
        """Positive semi-definite stiffness matrix K with u^T K u = int |grad u|^2 (P1 elements)."""
        P, F = self.X, self.F
        rows, cols, vals = [], [], []
        for k in range(3):
            i, j, o = F[:, (k + 1) % 3], F[:, (k + 2) % 3], F[:, k]
            u, v = P[i] - P[o], P[j] - P[o]
            cross = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
            cot = (u * v).sum(axis=1) / np.maximum(cross, 1e-18)
            w = 0.5 * cot
            rows += [i, j, i, j]
            cols += [j, i, i, j]
            vals += [-w, -w, w, w]
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(self.n, self.n))

    # -------------------------------------------------------------- neighbourhoods and distances
    def adjacency(self, weighted: bool = True) -> sp.csr_matrix:
        e = self.edges
        w = np.linalg.norm(self.X[e[:, 1]] - self.X[e[:, 0]], axis=1) if weighted else np.ones(len(e))
        A = sp.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(self.n, self.n))
        return (A + A.T).tocsr()

    def geodesic_from(self, nodes) -> np.ndarray:
        """Graph-geodesic distance on the rest mesh from a set of nodes."""
        return dijkstra(self.adjacency(), directed=False, indices=np.atleast_1d(nodes), min_only=True)

    def smoother(self) -> sp.csr_matrix:
        """Row-stochastic one-ring averaging operator S (node itself included)."""
        A = self.adjacency(weighted=False) + sp.eye(self.n)
        d = np.asarray(A.sum(axis=1)).ravel()
        return sp.diags(1.0 / d) @ A

    def farthest_points(self, k: int, allowed: np.ndarray | None = None, seed_node: int | None = None) -> np.ndarray:
        """k nodes by farthest-point sampling (Euclidean on Omega) among the allowed ones."""
        cand = np.arange(self.n) if allowed is None else np.flatnonzero(allowed)
        P = self.X[cand]
        first = int(np.argmin(np.linalg.norm(P - P.mean(axis=0), axis=1))) if seed_node is None else int(seed_node)
        chosen = [first]
        d = np.linalg.norm(P - P[first], axis=1)
        for _ in range(k - 1):
            nxt = int(np.argmax(d))
            chosen.append(nxt)
            d = np.minimum(d, np.linalg.norm(P - P[nxt], axis=1))
        return cand[np.array(chosen)]

    # -------------------------------------------------------------- point location on Omega
    def locator(self, cells: int = 48) -> "Locator":
        return Locator(self, cells)


class Locator:
    """Barycentric coordinates of points of Omega in the rest triangulation (uniform-grid buckets)."""

    def __init__(self, mesh: SheetMesh, cells: int = 48):
        self.mesh = mesh
        lo, hi = mesh.bbox
        self.lo, self.size = lo, np.maximum(hi - lo, 1e-9)
        self.cells = cells
        self.buckets = [[] for _ in range(cells * cells)]
        tri = mesh.X[mesh.F]
        tlo, thi = tri.min(axis=1), tri.max(axis=1)
        for f in range(len(mesh.F)):
            i0, j0 = self._cell(tlo[f])
            i1, j1 = self._cell(thi[f])
            for i in range(i0, i1 + 1):
                for j in range(j0, j1 + 1):
                    self.buckets[j * cells + i].append(f)

    def _cell(self, p):
        c = np.clip(((np.asarray(p) - self.lo) / self.size * self.cells).astype(int), 0, self.cells - 1)
        return int(c[0]), int(c[1])

    def locate(self, p: np.ndarray):
        """(triangle, barycentric weights) of p, or of the nearest node if p is outside Omega."""
        i, j = self._cell(p)
        X, F = self.mesh.X, self.mesh.F
        for f in self.buckets[j * self.cells + i]:
            a, b, c = X[F[f]]
            T = np.array([[b[0] - a[0], c[0] - a[0]], [b[1] - a[1], c[1] - a[1]]])
            l1, l2 = np.linalg.solve(T, np.asarray(p) - a)
            if l1 >= -1e-9 and l2 >= -1e-9 and l1 + l2 <= 1.0 + 1e-9:
                return f, np.array([1.0 - l1 - l2, l1, l2])
        node = int(np.argmin(np.linalg.norm(X - p, axis=1)))
        f = int(np.flatnonzero((F == node).any(axis=1))[0])
        w = (F[f] == node).astype(float)
        return f, w

    def inside(self, p: np.ndarray) -> bool:
        i, j = self._cell(p)
        X, F = self.mesh.X, self.mesh.F
        for f in self.buckets[j * self.cells + i]:
            a, b, c = X[F[f]]
            T = np.array([[b[0] - a[0], c[0] - a[0]], [b[1] - a[1], c[1] - a[1]]])
            l1, l2 = np.linalg.solve(T, np.asarray(p) - a)
            if l1 >= -1e-9 and l2 >= -1e-9 and l1 + l2 <= 1.0 + 1e-9:
                return True
        return False

    def interpolate(self, field: np.ndarray, p: np.ndarray):
        f, w = self.locate(p)
        return w @ field[self.mesh.F[f]]
