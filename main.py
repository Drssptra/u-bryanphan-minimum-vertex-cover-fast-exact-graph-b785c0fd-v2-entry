"""Exact minimum vertex cover for graphs up to 40 vertices (v2).

Per connected component, cheapest exact method first:
  * bipartite components: Koenig's theorem -- size of a maximum matching
    (bitmask layering to test bipartiteness, greedy-seeded augmenting
    paths; skipped when there are too many edges to be bipartite);
  * kernel reductions (worklist): isolated vertices drop out, a leaf
    forces its neighbour into the cover, a degree-2 vertex in a triangle
    forces the other two vertices in; skipped when the minimum degree
    is at least 3, where no reduction can fire;
  * otherwise a maximum clique in the complement graph (its size is the
    independence number alpha, answer n - alpha) by Tomita-style branch
    and bound with a greedy colouring bound over integer bitmasks,
    seeded with a greedy independent set.  Sparse cores are relabelled
    by degree first, which makes the colouring bound tighter; dense
    cores keep their labels, where relabelling costs more than it saves.
"""
import os
import sys

sys.setrecursionlimit(100000)

BIT = [1 << i for i in range(64)]


def _components(mask, adj):
    comps = []
    rest = mask
    while rest:
        seed = rest & -rest
        comp = seed
        frontier = seed
        rest ^= seed
        while frontier:
            nbrs = 0
            f = frontier
            while f:
                b = f & -f
                nbrs |= adj[b.bit_length() - 1]
                f ^= b
            frontier = nbrs & rest
            comp |= frontier
            rest ^= frontier
        comps.append(comp)
    return comps


def _bipartite_partition(mask, adj):
    """(black, white) masks if bipartite, else None.  Layer expansion:
    an edge inside one colour class is exactly an odd cycle."""
    black = 0
    white = 0
    rest = mask
    while rest:
        seed = rest & -rest
        black |= seed
        rest ^= seed
        frontier = seed
        to_white = True
        while frontier:
            nbrs = 0
            f = frontier
            while f:
                b = f & -f
                nbrs |= adj[b.bit_length() - 1]
                f ^= b
            nbrs &= mask
            if to_white:
                if nbrs & black:
                    return None
                frontier = nbrs & rest
                white |= frontier
            else:
                if nbrs & white:
                    return None
                frontier = nbrs & rest
                black |= frontier
            rest &= ~frontier
            to_white = not to_white
    return black, white


def _matching_size(black, white, adj):
    """Maximum bipartite matching; smaller side on the left, greedy seed
    in degree order, then Kuhn augmenting paths with timestamped marks."""
    if black.bit_count() > white.bit_count():
        black, white = white, black
    left = []
    m = black
    while m:
        b = m & -m
        v = b.bit_length() - 1
        m ^= b
        nbrs = adj[v] & white
        lst = []
        while nbrs:
            c = nbrs & -nbrs
            lst.append(c.bit_length() - 1)
            nbrs ^= c
        left.append((len(lst), v, lst))
    left.sort()
    match_r = [-1] * 64
    matched = [False] * 64
    size = 0
    for _, v, lst in left:
        for u in lst:
            if match_r[u] < 0:
                match_r[u] = v
                matched[v] = True
                size += 1
                break
    nbr_of = {v: lst for _, v, lst in left}
    seen = [0] * 64
    stamp = 0

    def augment(v):
        for u in nbr_of[v]:
            if seen[u] == stamp:
                continue
            seen[u] = stamp
            w = match_r[u]
            if w < 0 or augment(w):
                match_r[u] = v
                return True
        return False

    for _, v, _ in left:
        if not matched[v]:
            stamp += 1
            if augment(v):
                size += 1
    return size


def _kernel(mask, adj):
    """Drop isolated vertices; force leaf neighbours and the two other
    vertices of a degree-2 triangle into the cover.
    Returns (forced_count, reduced_mask)."""
    deg = [0] * 64
    stack = []
    m = mask
    while m:
        b = m & -m
        v = b.bit_length() - 1
        m ^= b
        d = (adj[v] & mask).bit_count()
        deg[v] = d
        if d <= 2:
            stack.append(v)
    forced = 0
    while stack:
        v = stack.pop()
        if not mask >> v & 1:
            continue
        nbrs = adj[v] & mask
        d = nbrs.bit_count()
        if d == 0:
            remove = BIT[v]
        elif d == 1:
            forced += 1
            remove = nbrs
        elif d == 2:
            a = (nbrs & -nbrs).bit_length() - 1
            c = (nbrs ^ BIT[a]).bit_length() - 1
            if not adj[a] >> c & 1:
                continue
            forced += 2
            remove = nbrs | BIT[v]
        else:
            continue
        mask &= ~remove
        r = remove
        while r:
            b = r & -r
            x = b.bit_length() - 1
            r ^= b
            w = adj[x] & mask
            while w:
                c = w & -w
                u = c.bit_length() - 1
                w ^= c
                deg[u] -= 1
                if deg[u] <= 2:
                    stack.append(u)
    return forced, mask


def _alpha_clique(mask, adj, best, verts, dense):
    """Exact independence number via maximum clique in the complement,
    Tomita branch and bound with greedy colouring bound.  `best` is a
    lower bound already known; `verts` is (degree, vertex) sorted."""
    if dense:
        adj_c = [0] * 64
        keep = [0] * 64
        m = mask
        while m:
            b = m & -m
            v = b.bit_length() - 1
            m ^= b
            adj_c[v] = mask & ~adj[v] & ~b
            keep[v] = mask & (adj[v] | b)
        cand0 = mask
    else:
        # low original degree first == high complement degree first
        n = len(verts)
        pos = [-1] * 64
        for i, (_, v) in enumerate(verts):
            pos[v] = i
        full = (1 << n) - 1
        adj_c = [0] * n
        keep = [0] * n
        for i, (_, v) in enumerate(verts):
            nbrs = adj[v] & mask
            mapped = 0
            while nbrs:
                b = nbrs & -nbrs
                mapped |= BIT[pos[b.bit_length() - 1]]
                nbrs ^= b
            adj_c[i] = full & ~mapped & ~BIT[i]
            keep[i] = mapped | BIT[i]
        cand0 = full
    bit = BIT

    def expand(depth, cand):
        nonlocal best
        # Greedy colouring of the complement: each colour class is a
        # clique of the original graph, so a vertex coloured k can only
        # extend the current clique to depth + k.
        order = []
        bounds = []
        oappend = order.append
        bappend = bounds.append
        colour = 0
        p = cand
        while p:
            colour += 1
            avail = p
            while avail:
                b = avail & -avail
                v = b.bit_length() - 1
                avail ^= b
                p ^= b
                oappend(v)
                bappend(colour)
                avail &= keep[v]
        for i in range(len(order) - 1, -1, -1):
            if depth + bounds[i] <= best:
                return
            v = order[i]
            new_cand = cand & adj_c[v]
            if new_cand:
                expand(depth + 1, new_cand)
            elif depth + 1 > best:
                best = depth + 1
            cand ^= bit[v]

    expand(0, cand0)
    return best


def _solve_component(mask, adj):
    n = mask.bit_count()
    if n <= 2:
        return n - 1 if n == 2 else 0
    verts = []
    deg_sum = 0
    m = mask
    while m:
        b = m & -m
        v = b.bit_length() - 1
        m ^= b
        d = (adj[v] & mask).bit_count()
        deg_sum += d
        verts.append((d, v))
    edges = deg_sum // 2
    if edges == n * (n - 1) // 2:
        return n - 1
    if edges <= n * n // 4:
        part = _bipartite_partition(mask, adj)
        if part is not None:
            return _matching_size(part[0], part[1], adj)
    verts.sort()
    if verts[0][0] <= 2:
        forced, reduced = _kernel(mask, adj)
        if not reduced:
            return forced
        if reduced != mask:
            total = forced
            for comp in _components(reduced, adj):
                if comp & (comp - 1):
                    total += _solve_component(comp, adj)
            return total
    # greedy independent set in ascending degree order: lower bound
    rest = mask
    alpha_lb = 0
    for _, v in verts:
        if rest >> v & 1:
            alpha_lb += 1
            rest &= ~(adj[v] | BIT[v])
    alpha = _alpha_clique(mask, adj, alpha_lb, verts, deg_sum > 12 * n)
    return n - alpha


def solve_graph(n, adj):
    mask = 0
    for v in range(n):
        if adj[v]:
            mask |= BIT[v]
    total = 0
    for comp in _components(mask, adj):
        total += _solve_component(comp, adj)
    return total


def solve_bytes(data):
    nums = list(map(int, data.split()))
    if not nums:
        return []
    t = nums[0]
    idx = 1
    answers = []
    bit = BIT
    append = answers.append
    for _ in range(t):
        n = nums[idx]
        m = nums[idx + 1]
        idx += 2
        adj = [0] * n
        seg = iter(nums[idx:idx + 2 * m])
        idx += 2 * m
        for u, v in zip(seg, seg):
            adj[u] |= bit[v]
            adj[v] |= bit[u]
        append(solve_graph(n, adj))
    return answers


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    except OSError:
        names = []
    if names:
        os.umask(0o022)
        os.makedirs(out_dir, exist_ok=True)
        for name in names:
            with open(os.path.join(in_dir, name), "rb") as fh:
                answers = solve_bytes(fh.read())
            with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
                fh.write("".join("%d\n" % a for a in answers))
    else:
        answers = solve_bytes(sys.stdin.buffer.read())
        sys.stdout.write("".join("%d\n" % a for a in answers))


if __name__ == "__main__":
    main()
