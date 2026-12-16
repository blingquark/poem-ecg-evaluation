import unittest
from statistics import mean

import numpy as np
import torch

from poem import (
    accounting,
    blind,
    data,
    metrics,
    objective,
    paired,
    peaks,
    pretrain,
    selection,
    study,
    tables,
    train,
    windows,
)


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_roles(self):
        self.assertEqual(len(windows.patients()), 8000)
        self.assertEqual(windows.flags("hard").sum(), 10000)
        for db, k in zip(tables.DB, [1, 4, 5]):
            cfg = data.protocol(db)
            self.assertEqual(len(cfg["folds"]), k)
            groups = set(cfg["records"].values())
            seen = set()
            for fold in cfg["folds"].values():
                test = set(fold["test"])
                self.assertFalse(seen & test)
                seen.update(test)
                a = sum(fold["validation"], [])
                self.assertEqual(len(a), len(set(a)))
                self.assertEqual(set(a), groups - test)
            if db == "MITBIH":
                self.assertNotIn("201", groups)
                self.assertIn("202", seen)
                self.assertEqual((len(groups - seen), len(seen)), (21, 22))
            else:
                self.assertEqual(seen, groups)

    def test_replay_all_selections(self):
        for db in tables.DB:
            for i, (steps, lam, alpha) in enumerate(study.LOCKED[db]):
                cs = []
                for r in tables.read("selection"):
                    if (r["db"], r["fold"]) != (db, f"F{i}"):
                        continue
                    cfg = dict(step=int(r["step"]))
                    if float(r["lambda"]):
                        cfg["lam"] = float(r["lambda"])
                    if float(r["alpha"]) != 1:
                        cfg["alpha"] = float(r["alpha"])
                    cs.append(
                        dict(
                            unit=db,
                            family=r["family"],
                            config=cfg,
                            metrics=dict(
                                S_AP=float(r["S_AP"]),
                                S_F1_group_equal=float(r["group_S_F1"]),
                            ),
                        )
                    )
                self.assertEqual(len(cs), 9 if db == "MITBIH" else 15)
                if db == "MITBIH":
                    choice = study.mit_choice(cs)
                else:
                    choice = selection.select_local(
                        db,
                        [c for c in cs if c["family"] != "WISE"],
                        [c for c in cs if c["family"] == "WISE"],
                    )["selected"]
                c = choice["config"]
                self.assertEqual(
                    (c["step"], c.get("lam", 0), c.get("alpha", 1)), (steps, lam, alpha)
                )

    def test_cost(self):
        for row in tables.read("cost"):
            group = [
                r
                for r in tables.read("timing")
                if all(r[k] == row[k] for k in ("model", "batch", "precision"))
            ]
            n = sum(int(r["n"]) for r in group)
            self.assertEqual((len(group), n), (9, 22405))
            self.assertAlmostEqual(
                1000 * sum(float(r["t_total_no_io"]) for r in group) / n,
                float(row["pooled_ms_per_beat"]),
            )

    def test_mask(self):
        mask = objective.masks(24, np.random.default_rng(41))
        h = mask[:, ::125]
        self.assertTrue((h.sum(1) == 10).all())
        self.assertFalse((h[:, 2:] & h[:, 1:-1] & h[:, :-2]).any())
        x = torch.randn(24, 2500)
        p = torch.ones_like(mask)

        def encoded(x):
            z = objective.normalize(x, p, ~mask)[0]
            return objective.Spectrum()(z, p, ~mask)

        self.assertTrue(torch.equal(encoded(x), encoded(x + mask * 1000)))

    def test_arms(self):
        x = torch.randn(2, 2500)
        p = torch.ones_like(x, dtype=torch.bool)
        h = objective.masks(2, np.random.default_rng(2))
        stats = dict(mu=np.zeros(33), std=np.ones(33))
        for arm in pretrain.SPEC["arms"]:
            m = pretrain.init(stats, arm)[0]
            loss = m(x, p, h)[0]
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            if m.latent:
                self.assertFalse(
                    any(a.grad is not None for a in m.teacher.parameters())
                )
            net = train.POEM(61, arm)
            net.encoder.load_state_dict(m.student.state_dict())
            z, a, b = net(
                x,
                p,
                torch.tensor([1250, 1250]),
                torch.zeros(2, 39),
                torch.zeros(2, 5, 250),
                torch.zeros(2, 12),
            )
            self.assertTrue(torch.equal(z, a + b))

    def test_results(self):
        for table, arm, expected in [
            ("table3", "POEM_Adapt", [44.06, 60.51, 64.23]),
            ("table4", "STMEM_TARGET", [13.46, 43.77, 62.21]),
            ("controls", "Direct Full", [50.33, 40.87, 62.47]),
        ]:
            cells = tables.summaries(table)
            self.assertEqual(
                [round(mean(cells[arm, d]), 2) for d in tables.DB], expected
            )
        y = np.array([0, 1, 2, 0, 1, 2])
        z = np.eye(3)[y]
        g = np.repeat([0, 1], 3)
        w = np.array([[1.0, 1.0], [2.0, 0.0]])
        self.assertAlmostEqual(metrics.score(y, z, g)["S_AP"], 1.0)
        np.testing.assert_allclose(paired.weighted_ap(y, g, z[:, 1], w), 100.0)

    def test_match_and_requests(self):
        peaks.test()
        accounting.tests()
        blind.tests()
