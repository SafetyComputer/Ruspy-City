"""Round-robin scheduling, score direction and shared opening invariants."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from ruspy_city import Game

import run_expert
from arena import round_robin as league
from arena import search_match, selfplay
from arena.report import summarize


class RoundRobinTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.specs = []
        for name in "ABCD":
            # Only the loader is mocked. Validate real paths and fingerprints.
            binary = self.root / f"{name}.pyd"
            binary.write_bytes(name.encode("ascii"))
            self.specs.append(f"{name}={binary}")
        self.options = dict(out=self.root / "league", nodes=1024, pairs=1, jobs=1, seed=17)
        self.load = self.enterContext(patch.object(search_match, "load_engine", side_effect=lambda p, _: p.stem))

    @staticmethod
    def fixture(left, right, prefixes, settings, folder, jobs):
        if left == "B" and right == "A":
            w, d, l = 1, 1, 0
        elif left == "C" and right == "A":
            w, d, l = 0, 1, 1
        else:
            w, d, l = 1, 0, 1

        def side(wins, draws, losses):
            points = wins + draws / 2
            return {"wdl": {"W": wins, "D": draws, "L": losses},
                    "points": points, "score_rate": points / 2}

        return {"candidate": side(w, d, l), "baseline": side(l, d, w)}

    def test_round_robin_shares_suite_and_scores_both_sides(self):
        with (patch.object(selfplay, "generate", return_value=[(83, 17)]) as generate,
              patch.object(selfplay, "run_match", side_effect=self.fixture) as run):
            result = league.tournament(self.specs[:3], **self.options)
        generate.assert_called_once_with("A", "17/round-robin", 1, set())
        self.assertEqual([c.args[:2] for c in run.call_args_list], [("B", "A"), ("C", "A"), ("C", "B")])
        for call in run.call_args_list:
            self.assertIs(call.args[2], generate.return_value)
            settings = call.args[3]
            self.assertEqual((settings["nodes"], settings["other_nodes"]), (1024, 1024))
            self.assertEqual(settings["candidate_sha256"], result["settings"]["sha256"][call.args[0]])
        self.assertEqual((result["matches"], result["games"]), (3, 6))
        self.assertFalse(result["fixed_opponents"])
        rows = result["standings"]
        self.assertEqual([(r["name"], r["points"]) for r in rows], [("B", 2.5), ("A", 2), ("C", 1.5)])
        self.assertEqual(rows[1]["vs"]["B"]["wdl"], {"W": 0, "D": 1, "L": 1})
        self.assertEqual(rows[1]["vs"]["C"]["points"], 1.5)
        saved = json.loads((self.options["out"] / "result.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, result)

    def test_fixed_opponents_never_face_each_other(self):
        with (patch.object(selfplay, "generate", return_value=[(83, 17)]),
              patch.object(selfplay, "run_match", side_effect=self.fixture) as run):
            result = league.tournament(self.specs, opponents=2, **self.options)
        self.assertEqual([c.args[:2] for c in run.call_args_list],
                         [("C", "A"), ("C", "B"), ("D", "A"), ("D", "B")])
        self.assertEqual([r["name"] for r in result["standings"]], ["D", "C"])
        self.assertEqual({r["name"] for r in result["fixed_opponents"]}, {"A", "B"})
        self.assertEqual(sum(r["points"] for r in result["standings"] + result["fixed_opponents"]), 8)

    def test_three_baselines_and_local_v7(self):
        flags = ["--against", "v3=old", "--against", "v6=recent", "--with-v7",
                 "--opponents", "3", "--seed", "17", "--out", str(self.options["out"])]
        with patch.object(run_expert, "resolve_commit", side_effect=["1" * 40, "2" * 40]):
            args = run_expert.round_robin_args(flags)
        self.assertEqual([name for _, name, _ in args.entries], ["v3", "v6", "v7"])
        with (patch.object(selfplay, "generate", return_value=[(83, 17)]),
              patch.object(selfplay, "run_match", side_effect=self.fixture) as run):
            league.tournament(self.specs, opponents=args.opponents, **self.options)
        self.assertEqual([c.args[:2] for c in run.call_args_list],
                         [("D", "A"), ("D", "B"), ("D", "C")])

    def test_equal_scores_keep_input_order(self):
        with (patch.object(selfplay, "generate", return_value=[(83, 17)]),
              patch.object(selfplay, "run_match", side_effect=self.fixture)):
            result = league.tournament([self.specs[i] for i in (1, 3, 2)], opponents=1, **self.options)
        self.assertEqual([(r["name"], r["points"]) for r in result["standings"]], [("D", 1), ("C", 1)])

    def test_cli_replays_real_swapped_games(self):
        self.load.side_effect = None
        self.load.return_value = Game
        out = self.options["out"]
        argv = ["round_robin", "--engine", self.specs[0], "--engine", self.specs[1],
                "--engine-commit", "A=" + "f" * 40,
                "--opponents", "1", "--nodes", "1024", "--pairs", "1",
                "--jobs", "1", "--seed", "17", "--out", str(out)]
        with patch("sys.argv", argv), redirect_stdout(io.StringIO()) as table:
            league.main()
        self.assertIn("Fixed opponents", table.getvalue())
        match = json.loads((out / "match-001/match.json").read_text(encoding="utf-8"))
        self.assertEqual(match["settings"]["baseline_commit"], "f" * 40)
        standings = json.loads((out / "result.json").read_text(encoding="utf-8"))
        self.assertEqual(standings["settings"]["commits"], {"A": "f" * 40})
        games = match["games"]
        self.assertEqual([g["search_color"] for g in games], ["Blue", "Green"])
        self.assertEqual(games[0]["Moves"], games[1]["Moves"])
        self.assertEqual(games[0]["prefix"], json.loads((out / "openings.json").read_text())[0])
        self.assertEqual(summarize(games, match["settings"])["candidate"]["points"], 1)

    def test_refuse_duplicates_invalid_schedules_and_overwrite(self):
        first, second = self.specs[:2]
        copy = self.root / "copy.so"
        copy.write_bytes(b"A")
        for specs, extra in (([first], {}), ([first, f"other={copy}"], {}),
                             ([first, "a" + second[1:]], {}), ([first, second], {"opponents": 2}),
                             ([first, second], {"nodes": 1023}), ([first, second], {"pairs": 0}),
                             ([first, second], {"jobs": 0}), ([first, "bad"], {})):
            with self.subTest(specs=specs, args=extra), self.assertRaises(ValueError):
                league.tournament(specs, **(self.options | extra))
        out = self.options["out"]
        self.assertFalse(out.exists())
        out.mkdir()
        sentinel = out / "result.json"
        sentinel.write_text("preserve", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            league.tournament(self.specs, **self.options)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "preserve")
        self.load.assert_not_called()

    def test_invalid_revision_metadata(self):
        for commits in ({"A": "short"}, {"missing": "a" * 40}):
            with self.assertRaises(ValueError):
                league.tournament(self.specs[:2], commits=commits, **self.options)
        argv = ["round_robin", "--engine", self.specs[0], "--engine", self.specs[1],
                "--engine-commit", "A=" + "a" * 40, "--engine-commit", "A=" + "b" * 40,
                "--seed", "17", "--out", str(self.options["out"])]
        with patch("sys.argv", argv), self.assertRaises(SystemExit):
            league.main()
        self.assertFalse(self.options["out"].exists())
        self.load.assert_not_called()

    def test_launcher_preserves_order_and_adds_current_last(self):
        argv = ["run_expert.py", "round-robin", "--against", "old=1234",
                "--engine", self.specs[0], "--against", "new=5678",
                "--seed", "17", "--pairs", "2", "--nodes", "1024", "--jobs", "1",
                "--opponents", "2", "--out", str(self.options["out"])]

        def build(commit, directory, env, cargo, flags, library, extension):
            self.assertIn("--offline", flags)
            self.assertIn("--locked", flags)
            return Path(directory) / commit / extension

        old, new = "1" * 40, "2" * 40
        with (patch("sys.argv", argv), patch.object(run_expert, "resolve_commit", side_effect=[old, new]),
              patch.object(run_expert, "historical_engine", side_effect=build),
              patch("shutil.which", return_value="cargo"), patch("shutil.copyfile"),
              patch("subprocess.run") as cargo, patch("subprocess.call", return_value=0) as launch):
            self.assertEqual(run_expert.main(), 0)
        self.assertIn("--offline", cargo.call_args.args[0])
        command = launch.call_args.args[0]
        entries = [command[i + 1] for i, arg in enumerate(command) if arg == "--engine"]
        self.assertEqual([e.split("=", 1)[0] for e in entries], ["old", "A", "new", "current"])
        self.assertIn(old, entries[0])
        self.assertIn(new, entries[2])
        self.assertEqual(command[command.index("--opponents") + 1], "2")
        revisions = [command[i + 1] for i, arg in enumerate(command) if arg == "--engine-commit"]
        self.assertEqual(revisions, ["old=" + old, "new=" + new])

    def test_launcher_rejects_collisions_before_compiling(self):
        flags = ["--out", str(self.options["out"]), "--seed", "17"]
        invalid = [["--against", "current=HEAD"], ["--against", "HEAD"],
                   ["--against", "a=HEAD", "--engine", self.specs[0]],
                   ["--against", "a=HEAD", "--against", "b=HEAD~0"],
                   ["--against", "a=HEAD", "--opponents", "2"]]
        with patch.object(run_expert, "resolve_commit", return_value="a" * 40):
            for args in invalid:
                with self.subTest(args=args), self.assertRaises(SystemExit):
                    run_expert.round_robin_args(flags + args)
            self.options["out"].mkdir()
            with self.assertRaises(SystemExit):
                run_expert.round_robin_args(flags + ["--against", "old=HEAD"])

    def test_revisions_build_in_independent_directories(self):
        def simulate(command, *, cwd, env, check):
            if command[0] == "git":
                self.assertEqual(env["GIT_NO_LAZY_FETCH"], "1")
                archive = Path(command[command.index("-o") + 1])
                with zipfile.ZipFile(archive, "x") as bundle:
                    bundle.writestr("src/lib.rs", command[command.index("--") - 1])
                return
            self.assertIn("--offline", command)
            target = Path(command[command.index("--target-dir") + 1])
            self.assertEqual(target.name, cwd.name)
            (target / "release").mkdir(parents=True)
            (target / "release/game.dll").write_bytes((cwd / "src/lib.rs").read_bytes())

        with patch.object(run_expert, "ROOT", self.root), patch("subprocess.run", side_effect=simulate):
            builds = [run_expert.historical_engine(c * 40, self.root, {}, "cargo",
                                                   ["--locked", "--offline"], "game.dll", "game.pyd")
                      for c in "ab"]
        self.assertEqual([path.read_bytes() for path in builds], [b"a" * 40, b"b" * 40])
