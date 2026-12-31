"""Find shared-board forks, same-player score drops and trace root comparisons."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from ruspy_city import Game

if __package__:
    from .audit_search import verify
    from .check_endgames import move_outcome
    from .time_control import position
else:
    from audit_search import verify
    from check_endgames import move_outcome
    from time_control import position


def points(data):
    groups = defaultdict(list)
    for i, g in enumerate(data["games"]):
        groups[g["opening"]].append((i, g))
    for pair in groups.values():
        if len(pair) != 2 or any("timeout" in g for i, g in pair):
            continue
        (i, a), (j, b) = pair
        if a["prefix"] != b["prefix"]:
            raise ValueError("Pair starts from different boards")
        for k, (u, v) in enumerate(zip(a["Moves"], b["Moves"])):
            if u != v:
                yield dict(reason="fork", games=[i, j], moves=a["Moves"][:k], actions=[u, v])
                break
        for i, g in pair:
            ticks = g.get("turns", [])
            offset = len(g["prefix"])
            # Compare only evaluations for the same side. Cap forced scores
            # to avoid sorting solely on distance to a proven or claimed win.
            def score(k):
                return max(-2000, min(2000, ticks[k][6]))
            drops = [(score(k) - score(k+2), k) for k in range(len(ticks)-2)
                     if abs(ticks[k][6]) < 29916 and offset + k >= 12]
            if drops:
                change, k = max(drops)
                if change >= 500:
                    yield dict(reason="drop", games=[i], moves=g["Moves"][:offset+k],
                               actions=[g["Moves"][offset+k]], change=change)


def check(row, budget):
    g = position(Game, row["moves"])
    player = len(row["moves"]) % 2
    proof = g.solve_endgame(budget)
    candidates = list(row["actions"])
    if proof and proof[0] not in candidates:
        candidates.append(proof[0])
    scores = {}
    for action in candidates:
        result = (proof[1] if proof and proof[0] == action
                  else move_outcome(g, action, player, budget))
        limit = verify(g, player, action, 9, True, budget)
        scores[action] = dict(outcome=result, in9=limit[0] if limit else None)
    # From the defender's root a ten-ply loss and, after the played
    # action, a nine-ply win for the attacker have the same deadline.
    danger = g.can_force_win(10, budget, opponent=True)
    before = danger[0] if danger else None

    def allows(a):
        h = g.clone()
        if not h.do_action(a, True):
            raise ValueError("Illegal defence")
        over, winner = h.is_game_over()
        if over:
            return winner == 1 - player
        check_after = h.can_force_win(9, budget)
        return check_after[0] if check_after else None

    after = allows(candidates[0])
    alternative = None
    if after and before is not True:
        for action in sorted(g.get_available_actions()):
            if action != candidates[0] and allows(action) is False:
                alternative = action
                break
    if after and (before is False or alternative is not None):
        status = "new_loss_within_ten"
    elif before is True:
        status = "already_lost_within_ten"
    elif after is False:
        status = "no_loss_within_ten"
    else:
        status = "unknown"
    # Proof of a strictly better alternative suffices even without a full root proof.
    played = scores[candidates[0]]["outcome"]
    loss = None
    if played is not None:
        if proof:
            loss = played < proof[1]
        elif played == 1:
            loss = False
        elif any(s["outcome"] is not None and s["outcome"] > played for s in scores.values()):
            loss = True
    return dict(row, root=proof, branches=scores, proved_loss_of_points=loss,
                bounded_loss=dict(before=before, after=after, status=status, defence=alternative))


def mine(path, out, jobs, budget):
    data = json.loads(path.read_text(encoding="utf-8"))
    with out.open("x", encoding="utf-8") as f, ThreadPoolExecutor(jobs) as pool:
        for r in pool.map(lambda row: check(row, budget), points(data)):
            print(json.dumps(dict(source=path.name, budget=budget, **r), separators=(",", ":")), file=f)


def trace(moves, depth, nodes, full, policy, clock_table=False):
    g = position(Game, moves)
    result, used, events = g.strategy_probe(depth, nodes, full, policy, True, clock_table)
    legal = {}
    for action in sorted(g.get_available_actions()):
        h = g.clone()
        if not h.do_action(action, True):
            raise ValueError("Cannot replay candidate")
        legal[action] = None if h.game_over() else -h.strategy_features()[0]
    rows = []
    for d, a, rank, reduction, alpha, beta, before, recheck, score, work in events:
        if score is None:
            bound = "interrupted"
        elif rank == 0:
            bound = "terminal"
        elif score <= alpha:
            bound = "upper"
        elif score >= beta:
            bound = "lower"
        else:
            bound = "inside"
        rows.append(dict(depth=d, action=a, nonterminal_rank=rank, reduction=reduction,
                         alpha=alpha, beta=beta, start=before, rechecked=recheck, score=score,
                         nodes=work if work is not None else used-before, window_result=bound))
    report = dict(moves=moves, depth=depth, budget=nodes, policy=policy, full_width=full,
                  clock_table=clock_table, static_by_move=legal, result=result, nodes=used, events=rows)
    if policy in ("escape", "late-escape") and clock_table and depth == 0:
        # Re-run outside the measured trace to audit the independent proof budget.
        answer, spent, activation = g.strategy_escape(nodes, policy == "late-escape")
        if (answer[:3], answer[3]) != (result, used):
            raise ValueError("Escape audit and trace disagree")
        report.update(proof_nodes=spent, verified_fallback=activation)
    return report


def replay_drop(match, row, budget):
    """Replay the candidate's v6 decision. Match the timing table and node count,
    but require the recorded action, depth and score to agree before attribution.
    """
    if row["reason"] != "drop":
        return None
    game = match["games"][row["games"][0]]
    ply = len(row["moves"])
    if game["Moves"][:ply] != row["moves"] or game["Moves"][ply] != row["actions"][0]:
        raise ValueError("Turning point does not belong to this match")
    if ("Blue", "Green")[ply % 2] != game["search_color"]:
        return None
    tick = game["turns"][ply - len(game["prefix"])]
    expected = (game["Moves"][ply], tick[6], tick[4])
    g = position(Game, row["moves"])
    result, _, events = g.strategy_probe(0, tick[3], False, "base", True, True)
    same = result == expected
    later = [r for r in events if r[0] > result[2] and r[1] == result[0] and r[8] is not None]
    warnings = []
    for record in later:
        if record[8] > -29916 or not same:
            continue
        limit = 30000 + record[8]
        h = g.clone()
        if not h.do_action(result[0], True):
            raise ValueError("Illegal replay")
        if h.game_over() or limit <= 1:
            continue
        child = h.can_force_win(limit - 1, budget)
        root = g.can_force_win(limit, budget, opponent=True)
        warnings.append(dict(limit=limit, after=child, before=root))
    return dict(games=row["games"], ply=ply, observed=expected, nodes=tick[3], result=result,
                reproduced=same, later=later, warnings=warnings)


def recheck(points_file, match_file, out, jobs, budget):
    match = json.loads(match_file.read_text(encoding="utf-8"))
    if match["settings"].get("candidate") not in ("v6", "base"):
        raise ValueError("This replay targets v6 as the candidate")
    with points_file.open(encoding="utf-8") as f:
        rows = list(map(json.loads, f))
    with out.open("x", encoding="utf-8") as f, ThreadPoolExecutor(jobs) as pool:
        results = pool.map(lambda r: replay_drop(match, r, budget), rows)
        for i, r in enumerate(results):
            if r is not None:
                print(json.dumps(dict(index=i, budget=budget, **r), separators=(",", ":")), file=f)
