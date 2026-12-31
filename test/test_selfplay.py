"""Paired league invariants, independent of the selected engine's strength."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ruspy_city import Game

from arena import search_match, selfplay
from arena.report import summarize


def position(prefix):
    game = Game(7, 7)
    for action in prefix:
        if not game.do_action(action, True):
            raise AssertionError(action)
    return game


class LeagueTests(unittest.TestCase):
    def test_diagonal_reflection_and_split(self):
        key = selfplay.position_key
        self.assertEqual(key(position([83, 7])), key(position([94, 18])))
        self.assertNotEqual(key(position([83, 7])), key(position([82, 7])))
        seen = set()
        screen = selfplay.generate(Game, "17/screen", 6, seen)
        verify = selfplay.generate(Game, "17/verify", 6, seen)
        self.assertEqual(screen, selfplay.generate(Game, "17/screen", 6, set()))
        self.assertEqual(list(map(len, verify)), [4, 8, 6, 10, 8, 12])
        self.assertEqual(len(seen), 12)
        for prefix in screen + verify:
            game = position(prefix)
            self.assertFalse(game.game_over())
            self.assertIn(key(game), seen)

    def test_green_moves_first_after_odd_prefix(self):
        options = dict(green_to_move=True)
        odd = selfplay.generate(Game, "17/verify", 6, set(), **options)
        self.assertEqual(list(map(len, odd)), [5, 9, 7, 11, 9, 13])
        self.assertEqual(odd, selfplay.generate(Game, "17/verify", 6, set(), **options))
        even = selfplay.generate(Game, "17/verify", 6, set())
        # The extra ply can trigger rejection even when both generators
        # start with the same random segment. Compare the first accepted
        # example and force a rejection to check isolation between indices.
        self.assertEqual(even[0], odd[0][:-1])
        blocked = {selfplay.position_key(position(odd[0]))}
        replacement = selfplay.generate(Game, "17/verify", 6, blocked, **options)
        self.assertNotEqual(replacement[0], odd[0])
        self.assertEqual(replacement[1:], odd[1:])
        for blue, green in zip(even, odd):
            self.assertEqual(len(blue) + 1, len(green))
            self.assertLess(abs(position(green).search_analysis(4096)[1]), 29_916)
        pair = [search_match.play_game(Game, Game, odd[0], 0, side, 1024, 1024)
                for side in range(2)]
        self.assertEqual(pair[0]["Moves"], pair[1]["Moves"])
        self.assertEqual(summarize(pair)["candidate"]["points"], 1)
        for record in pair:
            remaining = len(record["Moves"]) - len(odd[0])
            self.assertEqual(list(map(len, record["depths"])), [remaining // 2, (remaining + 1) // 2])

    def test_pairing_repeatability_and_no_overwrite(self):
        settings = {"nodes": 1024, "other_nodes": 1024, "openings": [0, 1]}
        suite = [(), (80, 19)]
        with TemporaryDirectory() as root, redirect_stdout(io.StringIO()):
            def run(jobs):
                folder = Path(root) / str(jobs)
                report = selfplay.run_match(Game, Game, suite, settings, folder, jobs)
                self.assertEqual(report["pair_wdl"], {"W": 0, "D": 2, "L": 0})
                games = json.loads((folder / "match.json").read_text())["games"]
                self.assertEqual(report, summarize(games, settings))
                for i in range(len(suite)):
                    saved = json.loads((folder / f"pair-{i:04}.json").read_text())
                    self.assertEqual(games[2*i:2*i+2], saved)
                    self.assertEqual(saved[0]["Moves"], saved[1]["Moves"])
                for game in games:
                    del game["seconds"]
                return games

            self.assertEqual(run(1), run(2))
            with self.assertRaises(FileExistsError):
                run(1)

    def test_published_verification_suites(self):
        root = Path(__file__).resolve().parents[1] / "arena" / "results" / "v3"
        seen = set()
        for path in root.glob("*.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            report = summarize(data["games"], data["settings"])
            self.assertEqual(2 * report["pairs"], len(data["games"]))
            for game in data["games"]:
                if game["search_color"] == "Blue":
                    key = selfplay.position_key(position(game["prefix"]))
                    self.assertNotIn(key, seen, path.name)
                    seen.add(key)
        self.assertEqual(len(seen), 80 + 32 + 64 + 48 + 1)

    def test_v4_control_matches_use_same_positions(self):
        root = Path(__file__).resolve().parents[1] / "arena" / "results" / "v4"

        def openings(name):
            data = json.loads((root / (name + ".json")).read_text(encoding="utf-8"))
            return [tuple(g["prefix"]) for g in data["games"] if g["search_color"] == "Blue"]

        first = openings("holdout-150k")
        high = openings("holdout-4m")
        cost = openings("calibrated")
        self.assertEqual(high, openings("same-4m-150k"))
        self.assertEqual(cost, openings("same-cost-150k"))
        keys = {selfplay.position_key(position(p)) for p in first + high + cost}
        self.assertEqual(len(keys), 128 + 32 + 80)

    def test_v5_suites_and_green_controls(self):
        root = Path(__file__).resolve().parents[1] / "arena" / "results" / "v5"
        seen = set()
        for rival in ("v3", "v4"):
            def suite(label):
                data = json.loads((root / f"{rival}-{label}.json").read_text(encoding="utf-8"))
                settings = data["settings"]
                self.assertEqual(settings["baseline_engine"], f"expert-{rival}")
                self.assertEqual(settings["engine"], "expert-v5")
                self.assertEqual(settings.get("green_to_move", False), label.startswith("green"))
                return [g["prefix"] for g in data["games"] if g["search_color"] == "Blue"]

            high = suite("holdout-4m")
            self.assertEqual(high, suite("same-4m-150k"))
            stats = [("holdout-150k", 128), ("calibrated", 80), ("holdout-4m", 32),
                     ("green-150k", 128)]
            if rival == "v4":
                stats.append(("green-repeat-150k", 128))
            for label, count in stats:
                prefixes = suite(label)
                self.assertEqual(len(prefixes), count)
                for prefix in prefixes:
                    self.assertEqual(len(prefix) % 2, int(label.startswith("green")))
                    key = selfplay.position_key(position(prefix))
                    self.assertNotIn(key, seen)
                    seen.add(key)

    def test_v6_budget_replays_and_replication(self):
        root = Path(__file__).resolve().parents[1] / "arena" / "results" / "v6"
        seen = set()
        builds = {}
        suites = {}
        for label, pairs, budget in [("v3-4m", 96, 4_000_000),
                                     ("v3-1200k", 96, 1_200_000),
                                     ("v3-200k", 96, 200_000),
                                     ("v3-repeat-4m", 48, 4_000_000),
                                     ("v5-4m", 24, 4_000_000)]:
            match = json.loads((root / f"{label}.json").read_text(encoding="utf-8"))
            settings = match["settings"]
            self.assertEqual(settings["engine"], "expert-v6")
            self.assertEqual(settings["baseline_engine"], "expert-" + label[:2])
            for side, engine in [("candidate", "v6"), ("baseline", label[:2])]:
                digest = settings[f"{side}_sha256"]
                self.assertEqual(builds.setdefault(engine, digest), digest)
            self.assertEqual(settings["nodes"], budget)
            self.assertEqual(settings["other_nodes"], budget)
            self.assertEqual(settings["openings"], list(range(pairs)))
            self.assertEqual(len(settings["strata"]), 2)
            prefixes = [g["prefix"] for g in match["games"][::2]]
            self.assertEqual(len(prefixes), pairs)
            for parity, group in enumerate(settings["strata"]):
                self.assertEqual(group["pairs"], pairs // 2)
                self.assertEqual(group["first_opening"], parity * (pairs // 2))
                self.assertEqual(int(group["green_to_move"]), parity)
                start = group["first_opening"]
                for prefix in prefixes[start:start + group["pairs"]]:
                    self.assertEqual(len(prefix) % 2, parity)
            suites[label] = prefixes
            if budget == 4_000_000:
                for prefix in prefixes:
                    key = selfplay.position_key(position(prefix))
                    self.assertNotIn(key, seen)
                    seen.add(key)
        self.assertEqual(suites["v3-4m"], suites["v3-1200k"])
        self.assertEqual(suites["v3-4m"], suites["v3-200k"])

    def test_direction_and_constant_scores(self):
        report = {"pairs": 30, "candidate_score_ci95": None,
                  "candidate": {"score_rate": 1}, "paired_sign_p_two_sided": 2**-29,
                  "pair_wdl": {"W": 30, "D": 0, "L": 0}}
        self.assertTrue(selfplay.evidence_of_gain(report))
        self.assertFalse(selfplay.evidence_of_gain(dict(report, pairs=29)))
        self.assertFalse(selfplay.evidence_of_gain(dict(report, paired_sign_p_two_sided=0.1)))
        self.assertFalse(selfplay.evidence_of_gain(dict(report, pair_wdl={"W": 6, "L": 24})))
        self.assertFalse(selfplay.evidence_of_gain(dict(report, candidate_score_ci95=[0.5, 0.9])))

    def test_legacy_arena_rejects_repeated_prefix_before_play(self):
        args = ["search_match", "--seed", "1", "--openings", "73", "127"]
        with patch("sys.argv", args), redirect_stderr(io.StringIO()) as errors:
            with self.assertRaises(SystemExit):
                search_match.main()
        self.assertIn("duplicate opening moves", errors.getvalue())
