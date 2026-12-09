"""Shortest Path Blitz: single-source shortest paths, fastest solver wins.

Reads one case from <input>/<id>.in and writes the answers to
<output>/<id>.out, where <input> and <output> are /input and /output
unless MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR say otherwise (the
scorer's own variables, so the same program runs locally unchanged).
The case is N M Q, then M directed edges "u v w" (non-negative integer
weights), then Q queries "s t". Each answer line is the exact minimum
total weight from s to t, or -1 when unreachable.

Method: group the queries by their source, answer each distinct
(s, t) pair once, and run Dijkstra (binary heap, exact Python integers)
from each distinct source, stopping as soon as every target asked from
that source is settled. The graph is stored in flat CSR arrays so the
relaxation loop touches plain lists, and the no-edge case is answered
without any search. Standard library only.
"""

import os
from heapq import heappop, heappush

INF = 1 << 62


def solve(in_path, out_path):
    with open(in_path, "rb") as f:
        raw = f.read()
    nums = list(map(int, raw.split()))
    n, m, q = nums[0], nums[1], nums[2]

    # Deduplicate query pairs first: the repeated-pairs test asks 50,000
    # queries over 25 pairs, so this is where the time is saved.
    pair_index = {}
    unique = []          # unique (s, t) pairs, in first-seen order
    order = []           # per query, index into `unique`
    pos = 3 + 3 * m
    for _ in range(q):
        s, t = nums[pos], nums[pos + 1]
        pos += 2
        key = (s, t)
        idx = pair_index.get(key)
        if idx is None:
            idx = len(unique)
            pair_index[key] = idx
            unique.append(key)
        order.append(idx)

    answers = [-1] * len(unique)

    if m == 0:
        # No edges: only s == t is reachable, at cost 0.
        for idx, (s, t) in enumerate(unique):
            if s == t:
                answers[idx] = 0
    else:
        # Flat CSR adjacency: head[u]..head[u+1] indexes to[] / w[].
        head = [0] * (n + 1)
        pos = 3
        for _ in range(m):
            head[nums[pos] + 1] += 1
            pos += 3
        for u in range(n):
            head[u + 1] += head[u]
        to = [0] * m
        w = [0] * m
        cursor = head[:-1][:]  # next free slot per node; head stays intact
        pos = 3
        for _ in range(m):
            u, v, wv = nums[pos], nums[pos + 1], nums[pos + 2]
            pos += 3
            slot = cursor[u]
            cursor[u] = slot + 1
            to[slot] = v
            w[slot] = wv

        by_source = {}
        for idx, (s, t) in enumerate(unique):
            by_source.setdefault(s, []).append((t, idx))

        heappush_local = heappush
        heappop_local = heappop
        for s, wanted in by_source.items():
            targets = {}
            for t, idx in wanted:
                targets.setdefault(t, []).append(idx)
            if len(targets) == 1 and s in targets:
                # Every query from this source is s == t: cost 0, no search.
                for idx in targets[s]:
                    answers[idx] = 0
                continue
            remaining = len(targets)
            dist = [INF] * n
            dist[s] = 0
            heap = [(0, s)]
            while heap and remaining:
                d, u = heappop_local(heap)
                if d != dist[u]:
                    continue
                hit = targets.get(u)
                if hit is not None:
                    for idx in hit:
                        answers[idx] = d
                    remaining -= 1
                    if remaining == 0:
                        break
                start = head[u]
                stop = head[u + 1]
                for e in range(start, stop):
                    v = to[e]
                    nd = d + w[e]
                    if nd < dist[v]:
                        dist[v] = nd
                        heappush_local(heap, (nd, v))

    out = "\n".join(str(answers[i]) for i in order)
    with open(out_path, "w") as f:
        f.write(out)
        f.write("\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    case_id = names[0][:-3]
    solve(os.path.join(in_dir, names[0]), os.path.join(out_dir, case_id + ".out"))


if __name__ == "__main__":
    main()
