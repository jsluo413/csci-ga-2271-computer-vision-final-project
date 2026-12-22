"""split and graph-cache checks with synthetic CSV inventories only."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from neuromend.reconnect_sources import inventory, sources


class SourceTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = dict(main="main", extra="extra", expansion="expansion", fixed="fixed", graph={})
        self.population = pd.DataFrame(
            {"group": ["g", "h", "g"], "part": ["fit", "review", "fit"]}, index=["1", "2", "3"]
        )
        for body, name in zip(self.population.index, sources(self.cfg), strict=True):
            path = self.root / name
            path.mkdir()
            self.cfg[name] = str(path)
            row = self.population.loc[body].to_dict()
            pd.DataFrame([dict(key=body + "_0", body=body, **row)]).to_csv(
                path / "events.csv", index=False
            )

    def test_duplicate_and_split_guards(self):
        self.assertEqual(inventory(self.cfg, self.population).body.tolist(), ["1", "2", "3"])
        expansion = Path(self.cfg["expansion"]) / "events.csv"
        df = pd.read_csv(expansion)
        for change in [dict(key="1_0"), dict(part="review"), dict(body=2), dict(part="test")]:
            df.assign(**change).to_csv(expansion, index=False)
            with self.assertRaises(ValueError):
                inventory(self.cfg)
        df.assign(body=4).to_csv(expansion, index=False)
        with self.assertRaises(ValueError):
            inventory(self.cfg, self.population)

    def test_only_reuse_complete_matching_graphs(self):
        from neuromend.reconnect_graph import reuse_base

        old = self.root / "old"
        new = self.root / "new"
        old.mkdir()
        new.mkdir()
        base = {k: v for k, v in self.cfg.items() if k != "expansion"}
        (old / "config.json").write_text(json.dumps(base))
        rows = pd.DataFrame(dict(body=["1", "2"], dataset=["main", "extra"]))
        inventory(base).to_csv(old / "events.csv", index=False)
        rows.iloc[:1].to_csv(old / "times.csv", index=False)
        for file in ("main_1.npz", "extra_2.npz", "fixed_2.npz"):
            (old / file).touch()
        with self.assertRaisesRegex(ValueError, "different"):
            reuse_base(old, new, dict(self.cfg, graph={"radius": 0.0}), False)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            reuse_base(old, self.root, self.cfg, False)
        rows.to_csv(old / "times.csv", index=False)
        _, timing = reuse_base(old, new, self.cfg, False)
        self.assertTrue(timing.reused.all())
        for file in ("main_1.npz", "extra_2.npz", "fixed_2.npz"):
            self.assertEqual((new / file).resolve(), old / file)


if __name__ == "__main__":
    unittest.main()
