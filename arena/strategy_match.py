"""Matched-clock screen and separate confirmation on fresh openings."""
import json
from pathlib import Path
from ruspy_city import Game
import ruspy_city

if __package__:
    from . import selfplay, timed, time_control as tc
    from .search_match import load_engine
else:
    import selfplay
    import timed
    import time_control as tc
    from search_match import load_engine


def factory(policy):
    # The local policies use the same build, timer, Python wrapper and table capacity.
    class Player:
        def __init__(self, w, h):
            self.game = Game(w, h)

        def __getattr__(self, name):
            return getattr(self.game, name)

        def search_timed(self, duration):
            return self.game.strategy_timed(duration, policy)

    return Player


def check_openings(prefixes, previous):
    prior = set()
    for moves in previous:
        prior.add(selfplay.position_key(tc.position(Game, moves)))
    local = {selfplay.position_key(tc.position(Game, p)) for p in prefixes}
    if len(local) != len(prefixes) or prior.intersection(local):
        raise ValueError("Opening collision, choose a new seed before play")


REDUCTIONS = ("sparse", "bound", "contour")


def match(extension, seed, pairs, jobs, out, versus=None, *, reductions=False, control=False):
    ref = load_engine(extension, "study_reference")
    challengers = REDUCTIONS if reductions else ("shield", "pressure")
    players = {name: factory(name) for name in ("base", *challengers)}
    players["v3"] = ref
    matches = [(name, "base") for name in challengers]
    previous = []
    archive = Path(__file__).parent / "clock-results"
    for path in sorted(archive.glob("*-v*.json")):
        previous.extend(g["prefix"] for g in json.loads(path.read_text(encoding="utf-8"))["games"][::2])
    if reductions:
        archive = Path(__file__).parent / "strategy-results"
        for path in sorted(archive.glob("*-*-*.json")):
            previous.extend(g["prefix"] for g in json.loads(path.read_text(encoding="utf-8"))["games"][::2])
    if versus:
        summaries = json.loads((versus / "results.json").read_text(encoding="utf-8"))
        if len(summaries) != len(matches):
            raise ValueError("Incomplete screening results")
        for i, pair in enumerate(matches):
            spec = json.loads((versus / f"match-{i}/settings.json").read_text(encoding="utf-8"))
            if (spec["candidate"], spec["baseline"]) != pair:
                raise ValueError("Unexpected screening players")
        winner = max(range(len(matches)), key=lambda k: summaries[k]["candidate"]["points"])
        selected = matches[winner][0]
        matches = [(selected, "base"), (selected, "v3")]
        previous.extend(json.loads((versus / "openings.json").read_text(encoding="utf-8")))
    if control:
        matches = [("base", "v3")]
    prefixes = timed.suite(ref, seed, pairs)
    check_openings(prefixes, previous)
    module = getattr(ruspy_city, "ruspy_city", ruspy_city)
    metadata = dict(seed=seed, reference="v3", policy="strategy", control="base = v6",
                    sha256={k: selfplay.fingerprint(extension if k == "v3" else Path(module.__file__))
                            for k in players})
    reports = timed.tournament(players, matches, prefixes, tc.Clock(925, 18500, 35),
                               jobs, out, metadata)
    for pair, r in zip(matches, reports):
        print(pair, r["candidate"]["wdl"], r["candidate"]["score_rate"], r["timeouts"])
