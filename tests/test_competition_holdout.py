"""scale review on tiny examples, including unknown winners and split rejection."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

try:
    import torch
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("Use an environment with PyTorch") from exc

from neuromend.competition_holdout import (
    check_enrollment,
    cohort,
    evaluation_record,
    grade,
    read_scale,
)
from neuromend.reconnect_data import Packed
from neuromend.reconnect_eval import references


def example():
    rows = []
    for i, (edge, label, span) in enumerate(
        [(1, "pos", 0.8), (0, "wrong_site", 0.3), (-1, "unknown", 0.2)]
    ):
        points = [[0.0, 0.0, 0.0], [span, 0.0, 0.0]]
        rows.append(
            dict(
                slot=i,
                y_edge=edge,
                label=label,
                pieces=[0, 1],
                target=0,
                centers=points,
                y_pair=1,
                site_mask=edge == 1,
                points_um=points,
            )
        )
    return dict(
        body="10",
        part="review",
        family="competition",
        mode="wide",
        proposal=3,
        key="10_3_wide",
        groups=[dict(id=0)],
        group="x",
        rank=[[0, 1]],
        candidates=rows,
    )


class ScaleReview(unittest.TestCase):
    def test_cohort_requires_new_bodies_and_widths(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sub in ("generation", "graph", "old"):
                (root / sub).mkdir()
            old = root / "old"
            (root / "population.csv").write_text("body,part,group\n10,review,x\n")
            (root / "events.csv").write_text(
                "key,body,part,group,mode,proposal,family\n" "one,10,review,x,wide,1,competition\n"
            )
            (root / "generation/summary.csv").write_text(
                "key,mode,body,width_um,kind\none,wide,10,1,mixed\n"
            )
            (root / "graph/config.json").write_text(json.dumps(dict(expansion=tmp, graph={})))
            for name in ("population", "events", "bodies"):
                (old / f"{name}.csv").write_text("body\n30\n")
            base = dict(main=str(old), extra=str(old), hard=dict(root=str(old)))
            (root / "base.json").write_text(json.dumps(base))
            plan = dict(base=root / "base.json", expansion=old)
            pop, events, *_ = cohort(root, plan, {})
            self.assertEqual((len(pop), len(events)), (1, 1))
            (old / "population.csv").write_text("body\n10\n")
            with self.assertRaisesRegex(ValueError, "Reused"):
                cohort(root, plan, {})

    def test_training_leakage_even_if_no_reference_for_body(self):
        pop = pd.DataFrame(dict(body=["10", "20"], group=["x", "y"]))
        data = pd.DataFrame([example()])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for record in ["20,z,new", "30,x,new", "30,z,10_3_wide"]:
                (root / "fit.csv").write_text("body,group,key\n" + record + "\n")
                with self.assertRaisesRegex(ValueError, "overlaps"):
                    check_enrollment(pop, data, root, {})
            (root / "fit.csv").write_text("body,group,key\n30,z,new\n")
            (root / "hard_fit.csv").write_text("body,group,part\n40,y,fit\n")
            with self.assertRaisesRegex(ValueError, "overlaps"):
                check_enrollment(pop, data, root, dict(hard=dict(loss_share=0.2)))
            self.assertEqual(check_enrollment(pop, data, root, {})["train_bodies"], 1)

    def test_certified_vs_unknown_and_packed_coordinates(self):
        event = example()
        record = evaluation_record(event, 0)
        data = pd.DataFrame([event]).assign(clouds=3, references=1, width_um=1.0, kind="mixed")
        score = np.zeros((3, 7))
        score[:, 0] = [1.0, 0.0, 2.0]
        result, _ = references([record], score, 1.0e-6)
        self.assertEqual(
            (result.at[0, "wrong_site"], result.at[0, "pair_top"]), ("right", "unknown")
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bodies").mkdir()
            (root / "graph").mkdir()
            (root / "bodies/10.jsonl").write_text(json.dumps(event) + "\n")
            np.save(root / "bodies/10.npy", np.zeros((3, 3, 2, 512, 3), np.float32))
            np.savez(
                root / "graph/expansion_10.npz", **{event["key"]: np.full((6, 2), -1, dtype=int)}
            )
            items, records = read_scale(root, data, dict(same=1, cross=1))
            pack = Packed(items, torch.device("cpu"), False)
            self.assertEqual(len(pack.xyz), 3)
            (root / "distance_audit.csv").write_text(
                "key,target,pos,center_margin\n10_3_wide,0,1,0.5\n"
            )
            cfg = json.loads(Path("configs/reconnect-mixed.json").read_text())
            plan = json.loads(Path("configs/reconnect-competition.json").read_text())
            scores = {f"baseline_{seed}": score for seed in cfg["train"]["seeds"]}
            grade(
                records,
                scores,
                dict(runs=["baseline"], reference="baseline"),
                plan,
                cfg,
                data,
                root,
                root,
            )
            tab = pd.read_csv(root / "summary.csv")
            mean = tab[tab.seed.eq("mean") & tab.method.eq("context")].iloc[0]
            self.assertEqual((mean.refs, mean.full_unknown, mean.rescued_distance), (1, 1, 1))
        event["rank"] = [[0, 2]]
        with self.assertRaisesRegex(ValueError, "Uncertified"):
            evaluation_record(event, 0)


if __name__ == "__main__":
    unittest.main()
