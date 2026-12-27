"""Exact fastest solver for the 4x4 sliding 15-puzzle.

Method (all answers are proven optimal by exact search):
  * Two disjoint additive pattern-database partitions of the 15 tiles into
    three groups of five, each also read through the board transpose, give
    three admissible heuristic readings.  For one reading the bound is
        Manhattan distance + 2 * sum of per-group residuals,
    where a group's residual is (pattern-database value - Manhattan
    distance of that group's tiles) / 2, capped at 3.  The pattern
    database of a group is the exact abstract distance in which moving a
    pattern tile costs 1 and moving the blank through a non-pattern tile
    costs 0, so the uncapped sum is the standard additive disjoint
    pattern-database bound; capping a residual at 3 only lowers it.
    The maximum of the three readings is admissible and consistent.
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
READINGS = [(0, False), (0, True), (1, False)]

GRP = [[0] * 16 for _ in range(3)]
SLOT = [[0] * 16 for _ in range(3)]
for _r, (_pi, _dual) in enumerate(READINGS):
    for _gi, _g in enumerate(PARTS[_pi]):
        for _si, _t in enumerate(_g):
            _tile = TAU[_t] if _dual else _t
            GRP[_r][_tile] = _r * 3 + _gi
            SLOT[_r][_tile] = _si
G0, G1, G2 = GRP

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
CD0, CD1, CD2 = CD
MK0, MK1, MK2 = MDK

NB2 = []
for _blank in range(16):
    _lst = []
    for _t in NB[_blank]:
        _deltas = [None] * 16
        for _tile in range(1, 16):
            _i = (_tile << 8) | (_blank << 4) | _t
            _deltas[_tile] = (
                GRP[0][_tile], GRP[1][_tile], GRP[2][_tile],
                CD0[_i], CD1[_i], CD2[_i],
                MK0[_i], MK1[_i], MK2[_i],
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
    # Reading order: partition 0, its transpose, partition 1.
    return [raw[0], raw[1], raw[2], raw[0], raw[1], raw[2],
            raw[3], raw[4], raw[5]]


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
    code = [0] * 9
    mask = [0] * 9
    res = [0] * 9
    sums = [0] * 3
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

    def dfs(board,blank,g,prev,md,s0,s1,s2,bound,code=code,mask=mask,res=res,T=T,NB2=NB2,tt=tt,ttget=tt.get,LOW=LOW,GOAL=GOAL,nb=nb,):
        if board==GOAL: return g
        old=ttget(board)
        if old is not None and old<=g: return None
        tt[board]=g
        ng=g+1; nextb=999
        for t,tt2,sh,deltas in NB2[blank]:
            if t==prev: continue
            tile=(board>>sh)&15
            g0,g1,g2,cd0,cd1,cd2,mk0,mk1,mk2,mdd,bdelta=deltas[tile]
            oc0,om0,or0=code[g0],mask[g0],res[g0]
            oc1,om1,or1=code[g1],mask[g1],res[g1]
            oc2,om2,or2=code[g2],mask[g2],res[g2]
            nc0=oc0+cd0; nm0=om0^mk0; ii=nc0*11+(t-(nm0&LOW[t]).bit_count()); nr0=(T[g0][ii>>2]>>((ii&3)<<1))&3
            nc1=oc1+cd1; nm1=om1^mk1; ii=nc1*11+(tt2-(nm1&LOW[tt2]).bit_count()); nr1=(T[g1][ii>>2]>>((ii&3)<<1))&3
            nc2=oc2+cd2; nm2=om2^mk2; ii=nc2*11+(t-(nm2&LOW[t]).bit_count()); nr2=(T[g2][ii>>2]>>((ii&3)<<1))&3
            ns0=s0+nr0-or0; ns1=s1+nr1-or1; ns2=s2+nr2-or2; nmd=md+mdd
            sm=ns0
            if ns1>sm: sm=ns1
            if ns2>sm: sm=ns2
            f=ng+nmd+2*sm
            if f>bound:
                if f<nextb: nextb=f
                continue
            nboard=board+bdelta
            if nboard==GOAL: return ng
            # apply first move
            code[g0]=nc0; mask[g0]=nm0; res[g0]=nr0
            code[g1]=nc1; mask[g1]=nm1; res[g1]=nr1
            code[g2]=nc2; mask[g2]=nm2; res[g2]=nr2
            # second ply inline
            ng2=ng+1
            for t2,tt22,sh2,deltas2 in NB2[t]:
                if t2==blank: continue
                tile2=(nboard>>sh2)&15
                h0,h1,h2,cd0b,cd1b,cd2b,mk0b,mk1b,mk2b,mddb,bdeltab=deltas2[tile2]
                oc0b,om0b,or0b=code[h0],mask[h0],res[h0]
                oc1b,om1b,or1b=code[h1],mask[h1],res[h1]
                oc2b,om2b,or2b=code[h2],mask[h2],res[h2]
                nc0b=oc0b+cd0b; nm0b=om0b^mk0b; ii=nc0b*11+(t2-(nm0b&LOW[t2]).bit_count()); nr0b=(T[h0][ii>>2]>>((ii&3)<<1))&3
                nc1b=oc1b+cd1b; nm1b=om1b^mk1b; ii=nc1b*11+(tt22-(nm1b&LOW[tt22]).bit_count()); nr1b=(T[h1][ii>>2]>>((ii&3)<<1))&3
                nc2b=oc2b+cd2b; nm2b=om2b^mk2b; ii=nc2b*11+(t2-(nm2b&LOW[t2]).bit_count()); nr2b=(T[h2][ii>>2]>>((ii&3)<<1))&3
                ns0b=ns0+nr0b-or0b; ns1b=ns1+nr1b-or1b; ns2b=ns2+nr2b-or2b; nmdb=nmd+mddb
                smb=ns0b
                if ns1b>smb: smb=ns1b
                if ns2b>smb: smb=ns2b
                fb=ng2+nmdb+2*smb
                if fb<=bound:
                    code[h0]=nc0b; mask[h0]=nm0b; res[h0]=nr0b
                    code[h1]=nc1b; mask[h1]=nm1b; res[h1]=nr1b
                    code[h2]=nc2b; mask[h2]=nm2b; res[h2]=nr2b
                    r=dfs(nboard+bdeltab,t2,ng2,t,nmdb,ns0b,ns1b,ns2b,bound)
                    code[h0]=oc0b; mask[h0]=om0b; res[h0]=or0b
                    code[h1]=oc1b; mask[h1]=om1b; res[h1]=or1b
                    code[h2]=oc2b; mask[h2]=om2b; res[h2]=or2b
                    if r is not None: return r
                    if nb[0]<nextb: nextb=nb[0]
                elif fb<nextb: nextb=fb
            code[g0]=oc0; mask[g0]=om0; res[g0]=or0
            code[g1]=oc1; mask[g1]=om1; res[g1]=or1
            code[g2]=oc2; mask[g2]=om2; res[g2]=or2
        nb[0]=nextb; return None
    bound = md + 2 * max(sums)
    while True:
        nb[0] = 999
        tt.clear()
        r = dfs(board, blank, 0, -1, md, sums[0], sums[1], sums[2],
                bound)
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
