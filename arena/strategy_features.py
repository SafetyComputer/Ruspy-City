"""Rule-based 7x7 diagnostics. No search, learned weights or future moves."""
from collections import Counter

if __package__:
    from .endgames import _component, _graph
else:
    from endgames import _component, _graph


FAMILIES = {
    "majority": ("center", "margin", "exposed"),
    "two_edges": ("threats", "new_cuts", "forks"),
    "defence": ("safe", "safe_squares", "safe_fraction"),
    "reserve": ("cheap", "cheap_squares", "local_cycles"),
    "tempo": ("delay", "race", "mobility_cut"),
    "entry": ("entries", "breach", "pinned"),
}
BASE = ("static", "cycles", "lead", "two", "three", "near1", "near2", "near3",
        "turn", "ties", "cells", "edges", "bridges", "ply", "blue", "candidate")


def _distance(edges, start, blocked=-1):
    dist = [99] * 49
    dist[start] = 0
    queue = [start]
    for u in queue:
        for v in edges[u]:
            if v != blocked and dist[v] == 99:
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist


def _reach(edges, start, blocked):
    reached = {start}
    for _ in range(3):
        reached = reached.union(*(edges[i] for i in reached))
        reached.discard(blocked)
    return reached


def _rank(edges, region):
    return 1 - len(region) + sum(len(edges[u] & region) for u in region) // 2


def _base(edges, a, b):
    # Reproduce v3's actual static score, including the mover bonus on tied turns.
    x, y = a[0], b[0]
    score = {}
    for i in (1, 2, 3):
        score[f"near{i}"] = sum((u <= i) - (v <= i) for u, v in zip(x, y))
    for i, key in enumerate(("lead", "two", "three"), 1):
        score[key] = sum((u + i <= v) - (v + i <= u) for u, v in zip(x, y))
    score["cycles"] = _rank(edges, a[1]) - _rank(edges, b[1])
    turns = [((u + 2) // 3, (v + 2) // 3) for u, v in zip(x, y)
             if 0 < min(u, v) < 99]
    score["turn"] = sum((u < v) - (v < u) for u, v in turns)
    score["ties"] = sum(u == v for u, v in turns)
    score["static"] = sum(score[k] * w for k, w in zip(
        ("cycles", "lead", "two", "three", "near1", "near2", "near3", "turn", "ties"),
        (90, 11, 10, 14, 4, 4, 6, 20, 12)))
    return score


def _targets(component, victim):
    # Return the endpoint on the strictly larger shore of each winning cut.
    start, n, _, _, bridges = component
    for u, v, low, high in bridges:
        gap = n - 2 * (high - low)
        inside = low <= start[victim] < high
        if (inside and gap > 0) or (not inside and gap < 0):
            yield (u if inside else v), abs(gap), (min(u, v), max(u, v))


def _center(component):
    # Weighted centroid block(s) of the bridge tree, including both on a tie.
    start, n, _, _, bridges = component
    result = {v for v, t in enumerate(start) if t >= 0}
    for _, _, low, high in bridges:
        gap = n - 2 * (high - low)
        if gap:
            result = {v for v in result if (low <= start[v] < high) == (gap < 0)}
    return result


def _side(edges, us, them, a, b, component, center, old):
    x, region = a
    y, _ = b
    near = {u for u in range(49) if x[u] <= 3}
    other = {u for u in range(49) if y[u] <= 3}
    targets = list(_targets(component, them))
    s = Counter()
    s["wins"] = sum(u in near for u, _, _ in targets)
    s["center"] = -min(12, min(x[u] for u in center))
    s["margin"] = max((gap for u, gap, _ in targets if x[u] <= 6), default=0)
    s["exposed"] = -sum(1 for u, _, _ in _targets(component, us) if y[u] <= 6)
    s["local_cycles"] = _rank(edges, near)
    s["race"] = sum(x[u] <= 3 < y[u] <= 6 for u in near)
    s["entries"] = -sum(v in region for u in other if u not in region for v in edges[u])
    s["breach"] = -len(other & region)
    free = _distance(edges, them)
    s["pinned"] = -sum(free[u] < 99 and y[u] == 99 for u in region)
    safe, cheap = set(), set()
    # A wall and the side of the wall on which the mover lands are separate.
    walls = {(min(u, v), max(u, v)) for u in near for v in edges[u]}
    for u, v in sorted(walls):
        edges[u].remove(v)
        edges[v].remove(u)
        child = _component(edges, them)
        stable = child[1] == component[1] and len(child[4]) == len(old)
        for dest in (u, v):
            if dest not in near:
                continue
            s["legal"] += 1
            if child[0][dest] < 0:
                if 2 * child[1] <= component[1]:
                    s["safe"] += 1
                    safe.add(dest)
                continue
            reply = _reach(edges, them, dest)
            if any(t in reply for t, _, _ in _targets(child, dest)):
                continue
            safe.add(dest)
            s["safe"] += 1
            reach = _reach(edges, dest, them)
            if stable and len(reach) >= len(near):
                cheap.add(dest)
                s["cheap"] += 1
            s["mobility_cut"] = max(s["mobility_cut"], len(other) - len(reply))
            s["delay"] = max(s["delay"], len((other - reply) & center))
            # Test opportunities if we could move again. This is not a forced win.
            fresh = [(t, e) for t, _, e in _targets(child, them) if e not in old and t in reach]
            if fresh:
                s["threats"] += 1
                s["new_cuts"] = max(s["new_cuts"], len(fresh))
                s["forks"] += len({t for t, _ in fresh}) >= 2
        edges[u].add(v)
        edges[v].add(u)
    s["safe_squares"] = len(safe)
    s["cheap_squares"] = len(cheap)
    s["safe_fraction"] = s["safe"] / s["legal"]
    return s


def describe(game):
    planes = game.get_state_planes()
    if game.game_over() or len(planes[0]) != 7 or len(planes[0][0]) != 7:
        raise ValueError("Expected a live 7x7 position")
    edges = _graph(planes)
    us, them = [7 * r + c for r, c in game.get_player_pos()]
    if not planes[4][0][0]:
        us, them = them, us
    component = _component(edges, us)
    center = _center(component)
    old = {(min(u, v), max(u, v)) for u, v, _, _ in component[4]}
    x = _distance(edges, us, them)
    y = _distance(edges, them, us)
    a = x, {i for i in range(49) if x[i] < y[i]}
    b = y, {i for i in range(49) if y[i] < x[i]}
    scores = _base(edges, a, b)
    me = _side(edges, us, them, a, b, component, center, old)
    opp = _side(edges, them, us, b, a, component, center, old)
    scores.update({k: me[k] - opp[k] for keys in FAMILIES.values() for k in keys})
    scores.update(cells=component[1], edges=component[2], bridges=len(old),
                  center_size=len(center), wins=me["wins"], opp_wins=opp["wins"],
                  us_safe=me["safe"], them_safe=opp["safe"], us_squares=me["safe_squares"],
                  them_squares=opp["safe_squares"], legal=me["legal"], opp_legal=opp["legal"])
    return scores
