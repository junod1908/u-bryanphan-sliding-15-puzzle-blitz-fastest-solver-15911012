"""Exact fastest solver for the 4x4 sliding 15-puzzle.

Method (all answers are proven optimal by exact search):
  * Two disjoint additive pattern-database partitions of the 15 tiles into
    three groups of five, each also read through the board transpose, give
    four admissible heuristic readings.  For one reading the bound is
        Manhattan distance + 2 * sum of per-group residuals,
    where a group's residual is (pattern-database value - Manhattan
    distance of that group's tiles) / 2, capped at 2.  The pattern
    database of a group is the exact abstract distance in which moving a
    pattern tile costs 1 and moving the blank through a non-pattern tile
    costs 0, so the uncapped sum is the standard additive disjoint
    pattern-database bound; capping a residual at 2 only lowers it.
    The maximum of the four readings is admissible and consistent.
  * Iterative-deepening A* (IDA*) with a transposition table proves the
    optimum: the bound starts at the heuristic value and rises to the
    smallest exceeded f-value until a solution is reached, so no shorter
    solution can exist.
  * tables.txt holds the six residual tables (one per group), each
    indexed by the packed positions of its five tiles and the blank's
    rank among the remaining cells, values packed two bits each,
    compressed with lzma and written as base64 text.
"""
import base64
import lzma
import os
import sys

sys.setrecursionlimit(10000)

PARTS = [[[1, 2, 3, 4, 6], [7, 8, 11, 12, 15], [5, 9, 10, 13, 14]],
         [[1, 2, 5, 6, 9], [3, 4, 7, 8, 12], [10, 11, 13, 14, 15]]]
TAU = [0, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 4, 8, 12]
NB = [(1, 4), (0, 2, 5), (1, 3, 6), (2, 7), (0, 5, 8), (1, 4, 6, 9),
      (2, 5, 7, 10), (3, 6, 11), (4, 9, 12), (5, 8, 10, 13),
      (6, 9, 11, 14), (7, 10, 15), (8, 13), (9, 12, 14), (10, 13, 15),
      (11, 14)]
TRANS = [(c % 4) * 4 + c // 4 for c in range(16)]
LOW = [(1 << i) - 1 for i in range(16)]
GOAL = sum(t << (4 * (t - 1)) for t in range(1, 16))
READINGS = [(0, False), (0, True), (1, False), (1, True)]

GRP = [[0] * 16 for _ in range(4)]
SLOT = [[0] * 16 for _ in range(4)]
for _r, (_pi, _dual) in enumerate(READINGS):
    for _gi, _g in enumerate(PARTS[_pi]):
        for _si, _t in enumerate(_g):
            _tile = TAU[_t] if _dual else _t
            GRP[_r][_tile] = _r * 3 + _gi
            SLOT[_r][_tile] = _si
G0, G1, G2, G3 = GRP

MDD = [0] * 4096
for _tile in range(1, 16):
    _hr, _hc = divmod(_tile - 1, 4)
    for _t in range(16):
        for _b in range(16):
            MDD[(_tile << 8) | (_t << 4) | _b] = (
                abs(_b // 4 - _hr) + abs(_b % 4 - _hc)
                - abs(_t // 4 - _hr) - abs(_t % 4 - _hc))

CD = []
MDK = []
for _r, (_pi, _dual) in enumerate(READINGS):
    _cd = [0] * 4096
    _mk = [0] * 4096
    for _tile in range(1, 16):
        for _blank in range(16):
            for _t in range(16):
                _i = (_tile << 8) | (_blank << 4) | _t
                if _dual:
                    _cd[_i] = (TRANS[_blank] - TRANS[_t]) << (16 - 4 * SLOT[_r][_tile])
                    _mk[_i] = (1 << TRANS[_blank]) | (1 << TRANS[_t])
                else:
                    _cd[_i] = (_blank - _t) << (16 - 4 * SLOT[_r][_tile])
                    _mk[_i] = (1 << _blank) | (1 << _t)
    CD.append(_cd)
    MDK.append(_mk)
CD0, CD1, CD2, CD3 = CD
MK0, MK1, MK2, MK3 = MDK

NB2 = []
for _blank in range(16):
    _lst = []
    for _t in NB[_blank]:
        _deltas = [None] * 16
        for _tile in range(1, 16):
            _i = (_tile << 8) | (_blank << 4) | _t
            _deltas[_tile] = (
                GRP[0][_tile], GRP[1][_tile], GRP[2][_tile], GRP[3][_tile],
                CD0[_i], CD1[_i], CD2[_i], CD3[_i],
                MK0[_i], MK1[_i], MK2[_i], MK3[_i],
                MDD[(_tile << 8) | (_t << 4) | _blank],
                (_tile << (4 * _blank)) - (_tile << (4 * _t)))
        _lst.append((_t, TRANS[_t], 4 * _t, _deltas))
    NB2.append(_lst)


def load_tables():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "tables.txt"), "rb") as fh:
        blob = lzma.decompress(base64.b64decode(fh.read()))
    size = len(blob) // 6
    raw = [blob[i * size:(i + 1) * size] for i in range(6)]
    # Reading order: partition 0, its transpose, partition 1, its transpose.
    return [raw[0], raw[1], raw[2], raw[0], raw[1], raw[2],
            raw[3], raw[4], raw[5], raw[3], raw[4], raw[5]]


def solve(cells, T):
    pos = [0] * 16
    board = 0
    md = 0
    for cell, t in enumerate(cells):
        pos[t] = cell
        board |= t << (4 * cell)
        if t:
            md += abs(cell // 4 - (t - 1) // 4) + abs(cell % 4 - (t - 1) % 4)
    blank = pos[0]
    code = [0] * 12
    mask = [0] * 12
    res = [0] * 12
    sums = [0] * 4
    for r, (pi, dual) in enumerate(READINGS):
        for gi, g in enumerate(PARTS[pi]):
            c = 0
            m = 0
            for si, t in enumerate(g):
                p = TRANS[pos[TAU[t]]] if dual else pos[t]
                c |= p << (16 - 4 * si)
                m |= 1 << p
            b = TRANS[blank] if dual else blank
            idx = r * 3 + gi
            code[idx] = c
            mask[idx] = m
            ii = c * 11 + (b - (m & LOW[b]).bit_count())
            res[idx] = (T[idx][ii >> 2] >> ((ii & 3) << 1)) & 3
            sums[r] += res[idx]
    nb = [999]
    tt = {}

    def dfs(board, blank, g, prev, md, s0, s1, s2, s3, bound,
            code=code, mask=mask, res=res, T=T, NB2=NB2, tt=tt,
            ttget=tt.get, LOW=LOW, GOAL=GOAL, nb=nb):
        if board == GOAL:
            return g
        old = ttget(board)
        if old is not None and old <= g:
            return None
        tt[board] = g
        ng = g + 1
        nextb = 999
        for t, tt2, sh, deltas in NB2[blank]:
            if t == prev:
                continue
            tile = (board >> sh) & 15
            (g0, g1, g2, g3, cd0, cd1, cd2, cd3,
             mk0, mk1, mk2, mk3, mdd, bdelta) = deltas[tile]
            oc0, om0, or0 = code[g0], mask[g0], res[g0]
            oc1, om1, or1 = code[g1], mask[g1], res[g1]
            oc2, om2, or2 = code[g2], mask[g2], res[g2]
            oc3, om3, or3 = code[g3], mask[g3], res[g3]
            nc0 = oc0 + cd0
            nm0 = om0 ^ mk0
            ii = nc0 * 11 + (t - (nm0 & LOW[t]).bit_count())
            nr0 = (T[g0][ii >> 2] >> ((ii & 3) << 1)) & 3
            nc1 = oc1 + cd1
            nm1 = om1 ^ mk1
            ii = nc1 * 11 + (tt2 - (nm1 & LOW[tt2]).bit_count())
            nr1 = (T[g1][ii >> 2] >> ((ii & 3) << 1)) & 3
            nc2 = oc2 + cd2
            nm2 = om2 ^ mk2
            ii = nc2 * 11 + (t - (nm2 & LOW[t]).bit_count())
            nr2 = (T[g2][ii >> 2] >> ((ii & 3) << 1)) & 3
            nc3 = oc3 + cd3
            nm3 = om3 ^ mk3
            ii = nc3 * 11 + (tt2 - (nm3 & LOW[tt2]).bit_count())
            nr3 = (T[g3][ii >> 2] >> ((ii & 3) << 1)) & 3
            ns0 = s0 + nr0 - or0
            ns1 = s1 + nr1 - or1
            ns2 = s2 + nr2 - or2
            ns3 = s3 + nr3 - or3
            nmd = md + mdd
            sm = ns0
            if ns1 > sm:
                sm = ns1
            if ns2 > sm:
                sm = ns2
            if ns3 > sm:
                sm = ns3
            f = ng + nmd + 2 * sm
            if f <= bound:
                code[g0] = nc0
                mask[g0] = nm0
                res[g0] = nr0
                code[g1] = nc1
                mask[g1] = nm1
                res[g1] = nr1
                code[g2] = nc2
                mask[g2] = nm2
                res[g2] = nr2
                code[g3] = nc3
                mask[g3] = nm3
                res[g3] = nr3
                r = dfs(board + bdelta,
                        t, ng, blank, nmd, ns0, ns1, ns2, ns3, bound)
                code[g0] = oc0
                mask[g0] = om0
                res[g0] = or0
                code[g1] = oc1
                mask[g1] = om1
                res[g1] = or1
                code[g2] = oc2
                mask[g2] = om2
                res[g2] = or2
                code[g3] = oc3
                mask[g3] = om3
                res[g3] = or3
                if r is not None:
                    return r
                if nb[0] < nextb:
                    nextb = nb[0]
            elif f < nextb:
                nextb = f
        nb[0] = nextb
        return None

    bound = md + 2 * max(sums)
    while True:
        nb[0] = 999
        tt.clear()
        r = dfs(board, blank, 0, -1, md, sums[0], sums[1], sums[2],
                sums[3], bound)
        if r is not None:
            return r
        bound = nb[0]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    tables = load_tables()
    answers = []
    for i in range(len(nums) // 16):
        answers.append(str(solve(nums[i * 16:(i + 1) * 16], tables)))
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
