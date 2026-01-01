"""The molecule side of CycloFlow: ring perception and atom order, the rigid-bond rule and the internal
coordinates (Section 3.1; Appendix C.2), the NeRF reconstruction (Eq. 10) and the ring-closure solve
(Section 3.4; Appendix C.5, Appendix F)."""
from collections import defaultdict, deque

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import BondType

from cycloflow.constants import GN_MAX_ITER, GN_RMS_TOL, LAMBDA0, PROX_W

RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------- geometry (numpy, dataset build)
def angle_at(c, i, b):
    v1 = i - c; v2 = b - c
    v1 /= np.linalg.norm(v1); v2 /= np.linalg.norm(v2)
    return np.arccos(np.clip(np.dot(v1, v2), -1, 1))


def dihedral(p1, p2, p3, p4):
    b0 = p1 - p2; b1 = p3 - p2; b2 = p4 - p3
    b1n = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    x = np.dot(v, w); y = np.dot(np.cross(b1n, v), w)
    return np.arctan2(y, x)


# ---------------------------------------------------------------- ring and atom order
def largest_ring(mol):
    rings = mol.GetRingInfo().AtomRings()
    if not rings:
        return None
    return max(rings, key=len)


def ring_order(mol, ring):
    """Ring atoms in cycle order, so that order[-1]-order[0] is the closing bond the sequential NeRF never
    places (Appendix C.2, "Where the ring closes"). The walk starts at the lowest-index CA whose two ring
    neighbours are an N and a C(=O) and steps towards the N, so it comes back from the C(=O) and the closing
    bond joins a carbonyl carbon to the next alpha carbon. A ring without such a CA is refused."""
    rs = set(ring)
    adj = {a: [] for a in ring}
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in rs and j in rs:
            adj[i].append(j); adj[j].append(i)
    def role_of(idx):
        a = mol.GetAtomWithIdx(idx)
        if a.GetAtomicNum() == 7:
            return "N"
        if a.GetAtomicNum() == 6:
            for nb in a.GetNeighbors():
                if nb.GetAtomicNum() == 8:
                    b = mol.GetBondBetweenAtoms(idx, nb.GetIdx())
                    if b.GetBondType() == Chem.BondType.DOUBLE:
                        return "CO"
            return "CA"
        return "X"
    cands = []
    for a in ring:
        nb = adj[a]
        if role_of(a) != "CA" or len(nb) != 2:
            continue
        roles = [role_of(x) for x in nb]
        if "CO" in roles and "N" in roles:
            cands.append((a, nb[roles.index("N")]))          # step to the N, come back from the C(=O)
    if not cands:
        raise ValueError("no alpha carbon between an N and a C(=O) on the macrocycle")
    start, first = min(cands)                                # lowest index: deterministic across rebuilds
    order = [start]; prev = None; cur = start
    while True:
        nxts = [x for x in adj[cur] if x != prev]
        if not nxts:
            break
        nxt = first if prev is None else nxts[0]
        if nxt == start:
            break
        order.append(nxt); prev, cur = cur, nxt
        if len(order) > len(ring):
            break
    return order if len(order) == len(ring) else None


# ---------------------------------------------------------------- rigid bonds (r_k)
def is_carbonyl_C(mol, idx):
    a = mol.GetAtomWithIdx(idx)
    if a.GetAtomicNum() != 6:
        return False
    for nb in a.GetNeighbors():
        if nb.GetAtomicNum() == 8:
            b = mol.GetBondBetweenAtoms(idx, nb.GetIdx())
            if b.GetBondType() == BondType.DOUBLE:
                return True
    return False


def is_rigid_bond(mol, i, j):
    """Appendix C.2: the bond a torsion is measured on is rigid when it is aromatic, double or triple,
    when it joins a carbonyl carbon to a nitrogen or an oxygen (the planar amide or ester), or when it lies
    in a ring of six atoms or fewer other than the macrocycle (a proline's pyrrolidine). Every other bond
    is rotatable. The macrocycle has at least twelve atoms, so a ring of six or fewer is never it."""
    bond = mol.GetBondBetweenAtoms(i, j)
    if bond.GetIsAromatic() or bond.GetBondType() in (BondType.DOUBLE, BondType.TRIPLE):
        return True
    ai = mol.GetAtomWithIdx(i); aj = mol.GetAtomWithIdx(j)
    if (is_carbonyl_C(mol, i) and aj.GetAtomicNum() in (7, 8)) or \
       (is_carbonyl_C(mol, j) and ai.GetAtomicNum() in (7, 8)):
        return True
    return any(bond.IsInRingSize(k) for k in (3, 4, 5, 6))


# ---------------------------------------------------------------- parse: order, ancestors, features
def heavy_adj(mol):
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    hs = set(heavy); adj = defaultdict(list)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in hs and j in hs:
            adj[i].append(j); adj[j].append(i)
    return heavy, adj


def fa_parse(mol):
    """Heavy atoms ring first (ring_order), then side chains outward (BFS). Each atom k >= 3 is placed from
    its ancestors anc[k] = (c, b, a): c its parent, b the earliest-placed neighbour of c, a the earliest-
    placed neighbour of b. Returns the order, the ancestors, r_k, the closure coordinates and the features."""
    ring = largest_ring(mol)
    if ring is None:
        return None
    bb = ring_order(mol, ring)
    if bb is None:
        return None
    n = len(bb)
    heavy, adj = heavy_adj(mol)
    order = list(bb); placed = set(bb)
    parent = {bb[k]: bb[k-1] for k in range(1, n)}; parent[bb[0]] = bb[1]  # dummy for ancestors
    q = deque(bb)
    while q:
        u = q.popleft()
        for v in sorted(adj[u]):
            if v not in placed:
                placed.add(v); parent[v] = u; order.append(v); q.append(v)
    if len(order) != len(heavy):
        return None  # disconnected
    oidx = {a: k for k, a in enumerate(order)}
    N = len(order)
    anc = np.zeros((N, 3), dtype=np.int64)
    rot_atom = np.zeros(N, dtype=bool)
    for k in range(N):
        if k < 3:
            anc[k] = [0, 1, 2]; continue
        d = order[k]; c = parent[d]
        cb = [x for x in adj[c] if x in oidx and oidx[x] < k and x != d]
        b = order[0] if not cb else min(cb, key=lambda x: oidx[x])
        ba = [x for x in adj[b] if x in oidx and oidx[x] < k and x != c]
        a = order[1] if not ba else min(ba, key=lambda x: oidx[x])
        anc[k] = [oidx[c], oidx[b], oidx[a]]
        rot_atom[k] = not is_rigid_bond(mol, c, b)          # r_k, from the bond c-b the torsion turns about
    # The six closure coordinates (Appendix F). R counts the rotatable ring torsions outside the three seam
    # torsions (nodes 0-2, which the flow always transports); three of them are reserved for the flow and the
    # solver takes the last min(6, R - 3), next to the closing bond. The set is topped up to six with ring
    # bond angles at the closing bond (ring atoms n-1 and 0): the angle at atom 0, held by node 1, then the
    # angle at atom n-1, held by node 0, then on back along the ring (nodes n-1, n-2, ...).
    ring_rot_atoms = [k for k in range(3, n) if rot_atom[k]]
    R = len(ring_rot_atoms)
    n_ct = max(0, min(6, R - 3))
    closure_tors = ring_rot_atoms[-n_ct:] if n_ct > 0 else []
    closure_ang = ([1, 0] + list(range(n - 1, 2, -1)))[:6 - n_ct]
    atomic = np.array([mol.GetAtomWithIdx(a).GetAtomicNum() for a in order], dtype=np.int64)
    # f_k: degree / 4, aromatic, in a ring, hydrogen count / 4, CIP code (R = +1, S = -1, else 0)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    _CIP = {"R": 1.0, "S": -1.0}
    node_feat = np.zeros((N, 5), dtype=np.float32)
    for k, aidx in enumerate(order):
        at = mol.GetAtomWithIdx(aidx)
        node_feat[k] = [at.GetDegree() / 4.0, float(at.GetIsAromatic()),
                        float(at.IsInRing()), at.GetTotalNumHs() / 4.0,
                        _CIP.get(at.GetPropsAsDict().get("_CIPCode"), 0.0)]
    # bonds and e_ij: single, multiple, aromatic, in a ring
    elist = []; efeat = []
    BT = Chem.BondType
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in oidx and j in oidx:
            bt = b.GetBondType()
            elist.append((oidx[i], oidx[j]))
            efeat.append([float(bt == BT.SINGLE), float(bt in (BT.DOUBLE, BT.TRIPLE)),
                          float(b.GetIsAromatic()), float(b.IsInRing())])
    idx = np.argsort([e[0] * N + e[1] for e in elist])
    edges = np.array(elist, dtype=np.int64)[idx].T
    edge_feat = np.array(efeat, dtype=np.float32)[idx]
    return dict(order=order, anc=anc, rot_atom=rot_atom,
                closure=np.array(closure_tors, dtype=np.int64),
                closure_ang=np.array(closure_ang, dtype=np.int64), n_ring=n, N=N,
                atomic=atomic, edges=edges, edge_feat=edge_feat, node_feat=node_feat)


def fa_internal(conf, P):
    """Internal coordinates of one conformer on the parse P: L, ANG, DIH [N] (row k places atom k from
    anc[k]), the Cartesian coordinates [N,3] in atom order, and wrap [3,3], the (L, ANG, DIH) that place ring
    atoms 0, 1, 2 again as the continuation of the ring past atom n-1 (the three seam coordinates)."""
    order = P["order"]; anc = P["anc"]; N = P["N"]
    pos = {a: np.array(conf.GetAtomPosition(a)) for a in order}
    coord = np.stack([pos[a] for a in order])
    L = np.zeros(N); ANG = np.zeros(N); DIH = np.zeros(N)
    for k in range(3, N):
        d = coord[k]; c = coord[anc[k, 0]]; b = coord[anc[k, 1]]; a = coord[anc[k, 2]]
        L[k] = np.linalg.norm(d - c)
        ANG[k] = angle_at(c, d, b)
        DIH[k] = dihedral(d, c, b, a)
    n = P["n_ring"]
    wrap = np.zeros((3, 3))
    for j in range(3):
        d = coord[j]; c = coord[(j-1) % n]; b = coord[(j-2) % n]; a = coord[(j-3) % n]
        wrap[j, 0] = np.linalg.norm(d - c)
        wrap[j, 1] = angle_at(c, d, b)
        wrap[j, 2] = dihedral(d, c, b, a)
    return L, ANG, DIH, coord, wrap


# ---------------------------------------------------------------- NeRF (Eq. 10), batched in torch
def torch_nerf(A, B, C, length, angle, dih):
    """Place D bonded to C: Eq. (10). A, B, C [., 3]; length, angle, dih [.]."""
    b2 = C - B
    b2n = b2 / b2.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    b1 = B - A
    n = torch.cross(b1, b2, dim=-1)
    nnorm = n.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    n = n / nnorm
    m = torch.cross(n, b2n, dim=-1)
    x = -length * torch.cos(angle)
    y = length * torch.sin(angle) * torch.cos(dih)
    z = length * torch.sin(angle) * torch.sin(dih)
    return C + b2n * x.unsqueeze(-1) + m * y.unsqueeze(-1) + n * z.unsqueeze(-1)


def nerf_build(anc, L, ANG, DIH, seed):
    """Eq. (10) composed along the atom order: P[:, :3] = seed, then atom k from its ancestors
    anc[:, k] = (parent, grandparent, great-grandparent) with its own L, ANG, DIH.
    anc [B, M, 3] long; L, ANG, DIH [B, M]; seed [B, 3, 3] -> P [B, M, 3]."""
    B, M = L.shape
    P = torch.zeros(B, M, 3, dtype=L.dtype, device=L.device); P[:, :3] = seed
    ar = torch.arange(B, device=L.device)
    for k in range(3, M):
        Pa = P[ar, anc[:, k, 2]]; Pb = P[ar, anc[:, k, 1]]; Pc = P[ar, anc[:, k, 0]]
        P[:, k] = torch_nerf(Pa, Pb, Pc, L[:, k], ANG[:, k], DIH[:, k])
    return P


def seed_triangle(L01, L12, A012):
    """Atoms 0-2 [S,3,3] in a canonical frame from their internal coordinates: atom 0 at the origin, atom 1
    on +x at |p1 - p0| = L01, atom 2 in the xy-plane at |p2 - p1| = L12 with the angle (p0, p1, p2) = A012."""
    P = L01.new_zeros(L01.shape[0], 3, 3)
    P[:, 1, 0] = L01
    P[:, 2, 0] = L01 - L12 * torch.cos(A012)
    P[:, 2, 1] = L12 * torch.sin(A012)
    return P


# ---------------------------------------------------------------- ring closure (Eqs. 13, 15)
# The ring is walked as a chain of n + 3 positions: ring atoms 0..n-1, then copies of atoms 0, 1, 2 placed
# by the three seam coordinates. The residual of Eq. (15) is the copies' offset from atoms 0-2.
def chain_anc(B, M, device):
    """Ancestors of the ring walk: position k is placed from k-1, k-2, k-3. [B, M, 3]."""
    k = torch.arange(M, device=device)
    return torch.stack([k - 1, k - 2, k - 3], -1).clamp_min(0).unsqueeze(0).expand(B, -1, -1)


def residual(P, n):
    return (P[:, n:n+3] - P[:, 0:3]).reshape(P.shape[0], 9)


def jac_mixed(P, n, tors, angs):
    """Analytic Jacobian [B, 9, len(tors) + len(angs)] of the residual. A torsion at chain position k turns
    every later atom about the bond (k-2, k-1): d atom = u x (atom - p_{k-1}). A bond angle at position k
    turns them about the normal of the plane (k-2, k-1, k) through its vertex k-1."""
    B = P.shape[0]
    cols = []
    closing = [n, n+1, n+2]
    for k in tors:
        pt = P[:, k-1]; u = P[:, k-1] - P[:, k-2]
        u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        col = torch.zeros(B, 9, device=P.device, dtype=P.dtype)
        for mi, mm in enumerate(closing):
            if k <= mm:
                col[:, 3*mi:3*mi+3] = torch.cross(u, P[:, mm] - pt, dim=-1)
        cols.append(col)
    for k in angs:
        c = P[:, k-1]; v1 = P[:, k-2] - c; v2 = P[:, k] - c
        w = torch.cross(v1, v2, dim=-1)
        w = w / w.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        col = torch.zeros(B, 9, device=P.device, dtype=P.dtype)
        for mi, mm in enumerate(closing):
            if k <= mm:
                col[:, 3*mi:3*mi+3] = torch.cross(w, P[:, mm] - c, dim=-1)
        cols.append(col)
    return torch.stack(cols, -1)


def apply_dof(DIH, ANG, tors, angs, x):
    """x [B, ndof] -> DIH with x at the torsion positions, ANG with x at the angle positions."""
    DIHu = DIH.clone(); ANGu = ANG.clone()
    nt = len(tors)
    if nt:
        DIHu[:, tors] = x[:, :nt]
    if len(angs):
        ANGu[:, angs] = x[:, nt:]
    return DIHu, ANGu


def gn_solve_mixed(seed, L, ANG, DIH, tors, angs, x0, n):
    """Damped Gauss-Newton solve of Eq. (13) for the closure coordinates u = (torsions at `tors`, angles at
    `angs`, chain positions), started from and regularised toward u0 = x0, the values the flow proposed.
    A step that raises the residual is rejected (and the damping raised). Each conformer stops on its own
    once the RMS of its residual (nine Cartesian components, three atoms) is below GN_RMS_TOL; the loop ends when every conformer has stopped or after
    GN_MAX_ITER iterations."""
    x = x0.clone(); B = seed.shape[0]; nd = x.shape[1]
    nt = len(tors)
    anc = chain_anc(B, L.shape[1], L.device)
    lam = torch.full((B, 1, 1), LAMBDA0, dtype=L.dtype, device=L.device)
    eye = torch.eye(nd, dtype=L.dtype, device=L.device).expand(B, -1, -1)
    with torch.no_grad():
        for _it in range(GN_MAX_ITER):
            DIHu, ANGu = apply_dof(DIH, ANG, tors, angs, x)
            P = nerf_build(anc, L, ANGu, DIHu, seed)
            r = residual(P, n); cost = (r*r).sum(-1)
            live = (cost / 9).sqrt() >= GN_RMS_TOL          # RMS over the 9 Cartesian residual components
            if not bool(live.any()):
                break
            J = jac_mixed(P, n, tors, angs)
            JtJ = J.transpose(1, 2) @ J
            Jtr = J.transpose(1, 2) @ r.unsqueeze(-1)
            dx = x - x0
            if nt > 0:                                     # torsion rows live on a circle
                dx = torch.cat([torch.atan2(torch.sin(dx[:, :nt]), torch.cos(dx[:, :nt])), dx[:, nt:]], 1)
            JtJ = JtJ + (PROX_W ** 2) * eye
            Jtr = Jtr + (PROX_W ** 2) * dx.unsqueeze(-1)
            step = torch.linalg.solve(JtJ + lam*eye, Jtr).squeeze(-1)
            xn = x - step
            DIHn, ANGn = apply_dof(DIH, ANG, tors, angs, xn)
            costn = (residual(nerf_build(anc, L, ANGn, DIHn, seed), n)**2).sum(-1)
            imp = ((costn < cost) & live).unsqueeze(-1)
            x = torch.where(imp, xn, x)
            lam = torch.where(imp.unsqueeze(-1), (lam*0.5).clamp_min(1e-9), lam*4.0)
    return x
