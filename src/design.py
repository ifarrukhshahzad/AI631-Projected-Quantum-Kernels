"""Week 4: circuit design, our own kernel, and noise channels.
Owner: Farrukh (week 4).

Answers the professor's Nov 29 feedback with exact (shot-free) simulations:
  * feature maps: our map (Ry + CNOT chain), the ZZ map of Havlicek et al.
    (same gates as Qiskit's zz_feature_map), a product map (no entanglement)
    and a map we designed (Ry + RZZ feature-product couplings),
  * entanglement topology: none, linear, ring, all-to-all,
  * number of layers L = 1 ... 6,
  * our own kernel: the PAIR-PROJECTED kernel, a projected kernel that also
    uses the two-qubit reduced states of neighbouring qubits,
  * noise channels: depolarising, bit-flip and phase-flip after every gate.

Everything is simulated with a small batched numpy simulator (all images at
once), so that every circuit is defined ONCE as a gate list and can also be
turned into a Qiskit circuit (to_qiskit) for drawings and cross-checks.
Qubit k is bit k of the basis-state index, as in Qiskit.
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector

from .common import cv_score_precomputed, evaluate_precomputed, mean_offdiag

MAPS = ("ours", "product", "zz", "ryzz")
MAP_LABELS = {"ours": "Ours: Ry + CNOT chain", "product": "Product: Ry only",
              "zz": "ZZ map (Havlicek et al.)", "ryzz": "Designed: Ry + RZZ"}
TOPOLOGIES = ("none", "linear", "ring", "full")
KERNELS = ("fidelity", "projected", "pair")
KERNEL_LABELS = {"fidelity": "Fidelity", "projected": "Projected",
                 "pair": "Pair-projected (ours)"}

# Matched tuning budget: 28 settings for every quantum kernel (as weeks 2-3)
C_GRID = (0.001, 0.01, 0.1, 1, 10, 100, 1000)
FID_ALPHAS = (0.5, 1.0, 2.0, np.pi)          # 4 x 7 C = 28
PROJ_ALPHAS = (1.0, 2.0)                      # 2 alphas x 2 gamma scales x 7 C = 28
GAMMA_SCALES = (0.5, 2.0)
ALL_ALPHAS = tuple(sorted(set(FID_ALPHAS) | set(PROJ_ALPHAS)))

_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.diag([1.0, -1.0]).astype(complex)
_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
PAULIS = {"X": _X, "Y": _Y, "Z": _Z}


# ---------------------------------------------------------------------------
# 1. Feature maps as gate lists
# ---------------------------------------------------------------------------
def pairs(n, topology):
    """Two-qubit pairs of an entangling block, in gate order."""
    if topology == "none" or n < 2:
        return []
    if topology == "linear":
        return [(i, i + 1) for i in range(n - 1)]
    if topology == "ring":
        return [(i, i + 1) for i in range(n - 1)] + ([(n - 1, 0)] if n > 2 else [])
    if topology == "full":
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    raise ValueError(topology)


def feature_map(name, n, layers=2, topology="linear"):
    """Gate list of a feature map. Each gate is (kind, qubits, angle) where
    angle is None or a function of the angle vector a (= alpha * x).

      ours    : [Ry(a_i) on every qubit, CNOT on every pair] x L
                (topology linear = the circuit of weeks 1-3)
      product : [Ry(a_i)] x L                     (no entanglement)
      zz      : [H, P(2 a_i), then for every pair CX, P(2(pi-a_i)(pi-a_j)), CX] x L
                (gate for gate Qiskit's zz_feature_map)
      ryzz    : [Ry(a_i), then RZZ(a_i a_j) on every pair] x L
                (our design: Ry loading as in our map, plus ZZ-style
                 feature-product couplings that only need neighbouring qubits)
    """
    if name == "product":
        topology = "none"
    P = pairs(n, topology)
    g = []
    for _ in range(layers):
        if name in ("ours", "product"):
            g += [("ry", (i,), (lambda a, i=i: a[:, i])) for i in range(n)]
            g += [("cx", p, None) for p in P]
        elif name == "zz":
            g += [("h", (i,), None) for i in range(n)]
            g += [("p", (i,), (lambda a, i=i: 2 * a[:, i])) for i in range(n)]
            for i, j in P:
                g += [("cx", (i, j), None),
                      ("p", (j,), (lambda a, i=i, j=j: 2 * (np.pi - a[:, i]) * (np.pi - a[:, j]))),
                      ("cx", (i, j), None)]
        elif name == "ryzz":
            g += [("ry", (i,), (lambda a, i=i: a[:, i])) for i in range(n)]
            g += [("rzz", (i, j), (lambda a, i=i, j=j: a[:, i] * a[:, j])) for i, j in P]
        else:
            raise ValueError(name)
    return g


def to_qiskit(gates, n):
    """The same gate list as a Qiskit circuit with parameters x[0..n-1]."""
    x = ParameterVector("x", n)
    qc = QuantumCircuit(n)
    for kind, q, f in gates:
        if f is not None:   # rebuild the symbolic angle from the numeric rule
            sym = f(_SymVec(x))
        if kind == "ry":
            qc.ry(sym, q[0])
        elif kind == "h":
            qc.h(q[0])
        elif kind == "p":
            qc.p(sym, q[0])
        elif kind == "cx":
            qc.cx(*q)
        elif kind == "rzz":
            qc.rzz(sym, *q)
    return qc


class _SymVec:
    """Lets the numeric angle rules a[:, i] run on a ParameterVector."""
    def __init__(self, x):
        self.x = x

    def __getitem__(self, idx):
        return self.x[idx[1]]


# ---------------------------------------------------------------------------
# 2. Batched simulator: states (pure) and density matrices (noisy)
# ---------------------------------------------------------------------------
def _ax(n, k):
    """Array axis of qubit k after reshaping a length-2^n vector to (2,)*n."""
    return n - 1 - k


def _u1(kind, theta):
    """(N, 2, 2) single-qubit unitaries."""
    if kind == "ry":
        c, s = np.cos(theta / 2), np.sin(theta / 2)
        U = np.zeros((len(theta), 2, 2), dtype=complex)
        U[:, 0, 0], U[:, 0, 1], U[:, 1, 0], U[:, 1, 1] = c, -s, s, c
        return U
    if kind == "p":
        U = np.zeros((len(theta), 2, 2), dtype=complex)
        U[:, 0, 0], U[:, 1, 1] = 1.0, np.exp(1j * theta)
        return U
    raise ValueError(kind)


def _apply1(T, U, axis):
    """Apply per-sample 2x2 matrices U (N,2,2) or a fixed (2,2) matrix on one
    qubit axis of T with shape (N, 2, ..., 2)."""
    T = np.moveaxis(T, axis, -1)
    T = np.einsum("...j,...ij->...i", T, U if U.ndim == 2 else
                  U.reshape((U.shape[0],) + (1,) * (T.ndim - 2) + (2, 2)))
    return np.moveaxis(T, -1, axis)


def _apply_gate(T, n, kind, q, theta, offset=1, conj=False):
    """Apply one gate to T (N, ..., 2^n axes starting at `offset`).
    conj=True applies the complex conjugate (for the column side of rho)."""
    if kind in ("ry", "p", "h"):
        U = _H if kind == "h" else _u1(kind, theta)
        if conj:
            U = U.conj()
        return _apply1(T, U, offset + _ax(n, q[0]))
    if kind == "cx":
        c, t = offset + _ax(n, q[0]), offset + _ax(n, q[1])
        T = T.copy()
        idx1 = [slice(None)] * T.ndim
        idx1[c] = 1
        sub = T[tuple(idx1)]
        tt = t - 1 if t > c else t
        T[tuple(idx1)] = np.flip(sub, axis=tt)
        return T
    if kind == "rzz":   # exp(-i theta/2 Z Z): phase depends on parity
        a, b = offset + _ax(n, q[0]), offset + _ax(n, q[1])
        z = np.array([1.0, -1.0])
        shape = [1] * T.ndim
        shape[a] = 2
        za = z.reshape(shape)
        shape = [1] * T.ndim
        shape[b] = 2
        zb = z.reshape(shape)
        th = theta.reshape((-1,) + (1,) * (T.ndim - 1))
        ph = np.exp(-0.5j * th * za * zb)
        return T * (ph.conj() if conj else ph)
    raise ValueError(kind)


def statevectors(gates, A):
    """Pure states, shape (N, 2^n), for angle rows A (N, n)."""
    A = np.asarray(A, float)
    N, n = A.shape
    T = np.zeros((N,) + (2,) * n, dtype=complex)
    T[(slice(None),) + (0,) * n] = 1.0
    for kind, q, f in gates:
        T = _apply_gate(T, n, kind, q, None if f is None else f(A))
    return T.reshape(N, -1)


# Noise channels (Nielsen & Chuang conventions, as in the week-3 report):
#   depolarising rho -> (1-p) rho + p I/2  = (1-3p/4) rho + p/4 (X.X + Y.Y + Z.Z)
#   bit flip     rho -> (1-p) rho + p X rho X
#   phase flip   rho -> (1-p) rho + p Z rho Z
CHANNELS = ("depolarizing", "bitflip", "phaseflip")


def _kraus_paulis(channel, p):
    if channel == "depolarizing":
        return [(1 - 3 * p / 4, _I), (p / 4, _X), (p / 4, _Y), (p / 4, _Z)]
    if channel == "bitflip":
        return [(1 - p, _I), (p, _X)]
    if channel == "phaseflip":
        return [(1 - p, _I), (p, _Z)]
    raise ValueError(channel)


def _channel(R, n, k, channel, p):
    """Apply a single-qubit Pauli channel on qubit k of rho R (N, (2,)*n, (2,)*n)."""
    if p == 0:
        return R
    out = 0
    for w, P in _kraus_paulis(channel, p):
        if w == 0:
            continue
        S = _apply1(R, P, 1 + _ax(n, k))
        S = _apply1(S, P.conj(), 1 + n + _ax(n, k))
        out = out + w * S
    return out


def density_matrices(gates, A, channel=None, p=0.0):
    """Noisy states rho(x), shape (N, 2^n, 2^n): after every gate the channel
    acts on each qubit the gate touched (for CNOT/RZZ: both qubits)."""
    A = np.asarray(A, float)
    N, n = A.shape
    R = np.zeros((N,) + (2,) * (2 * n), dtype=complex)
    R[(slice(None),) + (0,) * (2 * n)] = 1.0
    for kind, q, f in gates:
        th = None if f is None else f(A)
        R = _apply_gate(R, n, kind, q, th, offset=1)
        R = _apply_gate(R, n, kind, q, th, offset=1 + n, conj=True)
        if channel is not None:
            for k in q:
                R = _channel(R, n, k, channel, p)
    return R.reshape(N, 2 ** n, 2 ** n)


# ---------------------------------------------------------------------------
# 3. Features and kernels
# ---------------------------------------------------------------------------
def _expect(states, n, ops):
    """<prod_k ops[k]> for pure states (N, 2^n) or density matrices (N, 2^n, 2^n).
    ops: dict qubit -> 2x2 matrix."""
    N = len(states)
    if states.ndim == 2:
        T = states.reshape((N,) + (2,) * n)
        S = T
        for k, P in ops.items():
            S = _apply1(S, P, 1 + _ax(n, k))
        return np.einsum("ni,ni->n", T.reshape(N, -1).conj(), S.reshape(N, -1)).real
    R = states.reshape((N,) + (2,) * (2 * n))
    for k, P in ops.items():
        R = _apply1(R, P, 1 + _ax(n, k))          # P rho
    R = R.reshape(N, 2 ** n, 2 ** n)
    return np.einsum("nii->n", R).real              # Tr(P rho)


def pauli_features(states, n):
    """<X_k>, <Y_k>, <Z_k> for every qubit: shape (N, n, 3)."""
    return np.stack([np.stack([_expect(states, n, {k: PAULIS[p]}) for p in "XYZ"], -1)
                     for k in range(n)], 1)


def pair_correlators(states, n):
    """<P_i Q_{i+1}> for neighbouring qubits, P, Q in {X, Y, Z}: shape (N, n-1, 9)."""
    out = []
    for i in range(n - 1):
        out.append(np.stack([_expect(states, n, {i: PAULIS[p], i + 1: PAULIS[q]})
                             for p in "XYZ" for q in "XYZ"], -1))
    return np.stack(out, 1)


def projected_vectors(F):
    """Feature vectors whose squared Euclidean distance equals
    sum_k ||rho_k(x) - rho_k(x')||_F^2 = 0.5 * sum (Delta <P_k>)^2."""
    return np.sqrt(0.5) * np.asarray(F).reshape(len(F), -1)


def pair_vectors(F, C):
    """Our pair-projected kernel: feature vectors whose squared distance is
        sum_{i} ||rho_{i,i+1}(x) - rho_{i,i+1}(x')||_F^2
      = sum_i 0.25 * [ sum_P (D<P_i>)^2 + sum_Q (D<Q_{i+1}>)^2 + sum_PQ (D<P_i Q_{i+1}>)^2 ],
    i.e. the Frobenius distance of the two-qubit reduced states of all
    neighbouring pairs (rho_ij = 1/4 sum_PQ <P_i Q_j> P x Q)."""
    n = F.shape[1]
    if n < 2:
        return projected_vectors(F)
    parts = []
    for i in range(n - 1):
        parts += [F[:, i, :], F[:, i + 1, :], C[:, i, :]]
    return 0.5 * np.concatenate(parts, axis=1)


def gauss_kernel(VA, VB=None, gamma=1.0):
    VB = VA if VB is None else VB
    d2 = ((VA[:, None, :] - VB[None, :, :]) ** 2).sum(-1)
    return np.exp(-gamma * np.clip(d2, 0, None))


def median_d2(V):
    d2 = ((V[:, None, :] - V[None, :, :]) ** 2).sum(-1)
    return float(np.median(d2[~np.eye(len(V), dtype=bool)]))


def fidelity_kernel(SA, SB=None):
    """|<psi(x)|psi(x')>|^2 for pure states; Tr(rho rho') for density matrices
    (for noisy states this is the Hilbert-Schmidt overlap of the encoded
    states; its diagonal is the purity, < 1 under noise)."""
    SB = SA if SB is None else SB
    if SA.ndim == 2:
        return np.abs(SA.conj() @ SB.T) ** 2
    return np.einsum("aij,bji->ab", SA, SB).real


class EncodedSet:
    """All encodings of one split (train + test) at one alpha, with every
    feature the three kernels need. `states` are pure or mixed."""
    def __init__(self, states, n, n_train):
        self.n, self.nt = n, n_train
        self.F = pauli_features(states, n)
        self.C = pair_correlators(states, n) if n > 1 else None
        self.V = {"projected": projected_vectors(self.F),
                  "pair": pair_vectors(self.F, self.C) if n > 1 else projected_vectors(self.F)}
        Kf = fidelity_kernel(states)
        self.Kfid = (Kf[:n_train, :n_train], Kf[n_train:, :n_train])
        self.bloch = float(np.linalg.norm(self.F, axis=-1).mean())

    def kernel(self, kind, gscale=None):
        """(K_train, K_test) for one kernel; gamma by the median rule on
        TRAINING features (same rule as weeks 2-3)."""
        if kind == "fidelity":
            return self.Kfid
        V = self.V[kind]
        Vtr, Vte = V[:self.nt], V[self.nt:]
        med = median_d2(Vtr)
        gamma = gscale / med if med > 0 else gscale
        return gauss_kernel(Vtr, gamma=gamma), gauss_kernel(Vte, Vtr, gamma=gamma)

    def concentration(self):
        """Kernel-concentration diagnostics (before any bandwidth rescaling)."""
        Ktr = self.Kfid[0]
        off = Ktr[~np.eye(len(Ktr), dtype=bool)]
        return dict(fid_offdiag_mean=float(off.mean()), fid_offdiag_var=float(off.var()),
                    proj_median_d2=median_d2(self.V["projected"][:self.nt]),
                    pair_median_d2=median_d2(self.V["pair"][:self.nt]),
                    bloch=self.bloch)


def tune_kernel(kind, sets, ytr, yte, folds):
    """Matched 28-setting search on inner CV; returns (result dict, K_train).

    sets: {alpha: EncodedSet}. Fidelity: 4 alphas x 7 C. Projected and pair:
    2 alphas x 2 gamma scales x 7 C. Ties keep the first setting found.
    """
    best, Kbest = dict(score=-1.0), None
    if kind == "fidelity":
        grid = [(a, None) for a in FID_ALPHAS]
    else:
        grid = [(a, s) for a in PROJ_ALPHAS for s in GAMMA_SCALES]
    for a, s in grid:
        K, Kt = sets[a].kernel(kind, s)
        for C in C_GRID:
            sc = cv_score_precomputed(K, ytr, folds, C)
            if sc > best["score"]:
                best, Kbest = dict(score=sc, alpha=float(a), gscale=s, C=C), (K, Kt)
    res = evaluate_precomputed(*Kbest, ytr, yte, best["C"])
    return dict(best=best, **res, mean_K=mean_offdiag(Kbest[0])), Kbest[0]


# ---------------------------------------------------------------------------
# 4. One experiment = one circuit, one seed, all four label sets
# ---------------------------------------------------------------------------
LABEL_SETS = ("original", "eng_0.1", "eng_0.01", "eng_0.001")
_KINDS = {"SVM RBF (tuned)": "rbf", "SVM polynomial (tuned)": "poly",
          "SVM linear (tuned)": "linear"}
_LABEL_CACHE = {}


def label_sets(seed, n):
    """The 4 label sets of one split, with their saved classical results.

    original : T-shirt/Shirt; C* from results/tables/baselines_v2_*.json
    eng_<lam>: engineered labels (week 2, notebook 05), regenerated with the
               same fixed generator and checked against the saved json.
    Returns {name: dict(ytr, yte, c_star, acc_c_star, acc_logreg, KC)} where
    KC is the tuned C* kernel on training features (for g).
    """
    key = (seed, n)
    if key in _LABEL_CACHE:
        return _LABEL_CACHE[key]
    import json
    from .baselines import classical_gram
    from .common import RESULTS, get_split, make_preprocessor
    from .engineered import GEN_LAMBDAS, engineered_labels, generator_kernels
    Xtr, ytr0, Xte, yte0 = get_split(seed)
    Ftr = make_preprocessor(n, 1.0)(Xtr)(Xtr)
    out = {}
    b = json.loads((RESULTS / "tables" / f"baselines_v2_seed{seed}_q{n}.json").read_text())
    cs = b["c_star"]
    out["original"] = dict(ytr=ytr0, yte=yte0, c_star=cs, acc_c_star=b["results"][cs]["acc"],
                           acc_logreg=b["results"]["Logistic regression"]["acc"],
                           KC=classical_gram(_KINDS[cs], b["results"][cs]["params"], Ftr))
    KCg, KQg = generator_kernels(np.vstack([Xtr, Xte]), n)
    for lam in GEN_LAMBDAS:
        tag = f"{lam:g}".replace(".", "p")
        e = json.loads((RESULTS / "tables" / f"engineered_lam{tag}_seed{seed}_q{n}.json").read_text())
        lab, _ = engineered_labels(KCg, KQg, lam)
        ytr, yte = lab[:len(ytr0)], lab[len(ytr0):]
        assert e["train_pos"] == int((ytr == 1).sum()), "engineered labels differ from notebook 05"
        cs = e["c_star"]
        out[f"eng_{lam:g}"] = dict(ytr=ytr, yte=yte, c_star=cs, acc_c_star=e["acc_c_star"],
                                    acc_logreg=e["baselines"]["Logistic regression"]["acc"],
                                    KC=classical_gram(_KINDS[cs], e["baselines"][cs]["params"], Ftr))
    _LABEL_CACHE[key] = out
    return out


def run_circuit(map_name, n, seed, layers=2, topology="linear", channel=None, p=0.0,
                kernels=KERNELS, labels=LABEL_SETS):
    """Encode all 120 images of `seed` with one circuit (at every alpha of the
    grids), tune every kernel on every label set, and return one row per
    (kernel, label set): test accuracy, Delta A vs C*, g_gen vs C* (lambda
    0.1, training images, tuned kernel) and concentration diagnostics."""
    from .common import get_split, inner_folds, make_preprocessor
    from .geometry import geometric_difference
    Xtr, _, Xte, _ = get_split(seed)
    gates = feature_map(map_name, n, layers, topology)
    sets = {}
    for a in ALL_ALPHAS:
        tf = make_preprocessor(n, a)(Xtr)
        A = np.vstack([tf(Xtr), tf(Xte)])
        st = statevectors(gates, A) if channel is None else density_matrices(gates, A, channel, p)
        sets[a] = EncodedSet(st, n, len(Xtr))
    conc = sets[1.0].concentration()
    rows = []
    for lname in labels:
        L = label_sets(seed, n)[lname]
        folds = inner_folds(L["ytr"], seed)
        for kind in kernels:
            res, Ktr = tune_kernel(kind, sets, L["ytr"], L["yte"], folds)
            rows.append(dict(map=map_name, topology=topology if map_name != "product" else "none",
                             layers=layers, n=n, seed=seed, channel=channel, p=p,
                             labels=lname, kernel=kind, acc=res["acc"], auc=res["auc"],
                             best=res["best"], acc_c_star=L["acc_c_star"],
                             acc_logreg=L["acc_logreg"], c_star=L["c_star"],
                             delta_A=res["acc"] - L["acc_c_star"],
                             g=geometric_difference(L["KC"], Ktr)[0], **conc))
    return rows


def summarise(rows, keys, value):
    """Mean and population std over seeds of `value`, grouped by `keys`."""
    from collections import defaultdict
    grp = defaultdict(list)
    for r in rows:
        grp[tuple(r[k] for k in keys)].append(r[value])
    return {k: (float(np.mean(v)), float(np.std(v)), len(v)) for k, v in grp.items()}


def improves(mean, std):
    """Project improvement criterion (week 1): mean Delta A > its std."""
    return mean > std
