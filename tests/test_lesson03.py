"""离线核验第三课的切片、梯度、日期隔离、归档参数与回测。"""
import copy
import hashlib
import json
from pathlib import Path
import unittest

import nbformat
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

try:
    import torch
    from torch import nn
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = nn = None

LESSONS = Path(__file__).resolve().parents[1] / "lessons"
HERE = LESSONS / "03_sequence_alpha"
PREV = LESSONS / "02_factor_research" / "results" / "reference"
OUT = HERE / "results" / "reference"
NB = nbformat.read(HERE / "03_sequence_alpha.ipynb", as_version=4)
RUN = json.loads((OUT / "run.json").read_text(encoding="utf-8"))
SCOPE = dict(np=np, pd=pd, torch=torch, nn=nn, rankdata=rankdata, norm=norm, copy=copy,
             T=RUN["length"], WIDTH=RUN["width"], channels=RUN["channels"], SEEDS=RUN["seeds"])
TAGS = {"tokens", "projection", "increment", "metric", "panel"}
if torch is not None:
    TAGS |= {"batches", "gates", "encoders", "objective", "training", "specs", "weights", "symmetry"}
for cell in NB.cells:
    if TAGS.intersection(cell.metadata.get("tags", [])):
        exec(compile(cell.source, cell.id, "exec"), SCOPE)


def table(name, folder=OUT):
    return pd.read_csv(folder / f"{name}.csv", index_col=0)


class Lesson03Data(unittest.TestCase):
    def test_execution(self):
        nbformat.validate(NB)
        code = [c for c in NB.cells if c.cell_type == "code"]
        self.assertEqual([c.execution_count for c in code], list(range(1, len(code)+1)))
        outs = [o for c in code for o in c.outputs]
        self.assertFalse(any(o.output_type == "error" for o in outs))
        self.assertGreaterEqual(sum("image/png" in o.get("data", {}) for o in outs), 5)

    def test_windows_end_on_signal_day(self):
        dates = pd.bdate_range("2020-01-01", periods=6)
        assets = pd.Index(["A", "B"])
        rows = pd.DataFrame({"date": dates[[3, 4]], "asset": ["B", "A"]})
        cube = np.arange(12).reshape(6, 2, 1)
        got = SCOPE["windows"](cube, dates, assets, rows, 3)
        np.testing.assert_array_equal(got[:, :, 0], [[3, 5, 7], [4, 6, 8]])
        with self.assertRaises(ValueError):
            SCOPE["windows"](cube, dates, assets, rows, 5)

    def test_tokens_do_not_use_future_or_nonmember_stats(self):
        d = pd.bdate_range("2017-01-03", periods=7)
        c = pd.DataFrame(np.random.default_rng(7).uniform(8, 12, (7, 5)), index=d)
        pool = c.notna()
        pool.iloc[:, -1] = False
        bars = dict(close=c, open=c*.97+1, high=c+1, low=c-1, volume=c*30)
        tokens = SCOPE["make_tokens"]
        orig, _ = tokens(bars, pool, 3)
        for f in bars.values():
            f.iloc[5:] *= 3
            f.iloc[:, -1] *= 2
        altered, _ = tokens(bars, pool, 3)
        np.testing.assert_allclose(orig[:5, :-1], altered[:5, :-1])
        self.assertTrue(np.isfinite(orig).all())
        np.testing.assert_array_equal(orig[0, :, -1], 1)

    def test_projection_recovers_new_component(self):
        rng = np.random.default_rng(12)
        m, z = rng.normal(size=80), rng.normal(size=(80, 3))
        groups = [np.arange(35), np.arange(35, 80)]
        u = rng.normal(size=80)
        a = u+4*m+z@np.array([3., -2., .1])
        e, mix, report = SCOPE["isolate"](a, m, z, groups)
        self.assertLess(report.max_orthogonality_error.max(), 1e-9)
        for i in groups:
            B = np.column_stack([np.ones(len(i)), m[i], z[i]])
            clean = u[i] - B @ np.linalg.lstsq(B, u[i], rcond=None)[0]
            np.testing.assert_allclose(e[i], clean / clean.std(), atol=1e-10)
            np.testing.assert_allclose(2*mix[i]-e[i], (m[i]-m[i].mean())/m[i].std(), atol=1e-10)

    def test_validation_roundtrip(self):
        # 免训练模式从曲线重算跨种子统计，应复现参考表的全部有效数字。
        curve = pd.read_csv(OUT/"learning.csv", float_precision="round_trip")
        best = curve.loc[curve.groupby(["model","seed"]).valid_ic.idxmax()]
        summary = best.groupby("model").valid_ic.agg(seed_mean="mean", seed_std="std")
        saved = pd.read_csv(OUT/"validation.csv", index_col=0, dtype=str)
        for name, row in summary.iterrows():
            for key in ("seed_mean", "seed_std"):
                self.assertEqual(saved.loc[name, key], "%.12g" % row[key])

    def test_frozen_baseline_and_cash(self):
        nav, cost = table("nav"), table("cost_sensitivity")
        ref, paths = table("nav", PREV), table("ic_path")
        pd.testing.assert_index_equal(ref.index, nav.index)
        np.testing.assert_allclose(nav[["Equal","Manual"]], ref[["Equal","NeutralMix"]], atol=1e-8)
        np.testing.assert_allclose(paths.Manual, table("ic_path", PREV).NeutralMix,
                                   atol=1e-8, equal_nan=True)
        np.testing.assert_allclose(nav.iloc[-1]-1, cost.loc[10], atol=1e-8)
        np.testing.assert_allclose(100*cost.loc[10], table("performance")["累计 %"], atol=1e-8)
        self.assertEqual(nav.index[-1], RUN["last_mark"])

    def test_model_selection_and_paired_effect(self):
        val, paths = table("validation"), table("ic_path")
        main = val.loc[RUN["deep_candidates"], "ic"].idxmax()
        self.assertEqual(main, RUN["chosen"])
        self.assertEqual(len(paths), RUN["coverage"]["test"]["scheduled"])
        np.testing.assert_allclose(paths.mean(), table("holdout").ic, atol=1e-9)
        contrast = paths.Blend - paths.Manual
        stat = SCOPE["hac_mean"](contrast, RUN["hac_lag"])
        check = table("paired").loc[RUN["increment"]]
        for k in ("ic", "n", "se", "low", "high"):
            self.assertAlmostEqual(stat[k], check[k])
        learn = pd.read_csv(OUT / "learning.csv")
        self.assertEqual(len(learn), len(RUN["specs"])*len(RUN["seeds"])*RUN["epochs"])
        self.assertEqual(len(learn.drop_duplicates(["model", "seed", "epoch"])), len(learn))
        self.assertEqual(hashlib.sha256((OUT/"parameters.npz").read_bytes()).hexdigest(),
                         RUN["sha256_parameters"])


@unittest.skipUnless(torch is not None, "第三课模型测试需要 requirements-lesson03.txt")
class Lesson03Torch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        cls.models = SCOPE["load_parameters"](OUT / "parameters.npz")

    def test_gru_step(self):
        cell = nn.GRUCell(3, 5).double()
        x, h = torch.randn(4, 3).double(), torch.randn(4, 5).double()
        torch.testing.assert_close(SCOPE["manual_gru"](cell, x, h), cell(x, h))

    def test_loss_is_date_balanced_and_masks_missing_labels(self):
        # 第一天同序，第二天反序。忽略缺失的一行后，两个日期等权。
        p = torch.tensor([1., 2., 500., 9., 8., 7., 6.], dtype=torch.double, requires_grad=True)
        y = torch.tensor([1., 2., float("nan"), 1., 2., 3., 4.], dtype=torch.double)
        f = SCOPE["daily_loss"]
        loss = f(p, y, [3, 4], eps=0.)
        self.assertAlmostEqual(loss.item(), 1.)
        self.assertEqual(torch.autograd.grad(loss, p)[0][2].item(), 0.)
        expected = (f(p[:3], y[:3], [3], "MSE")+f(p[3:], y[3:], [4], "MSE"))/2
        torch.testing.assert_close(f(p, y, [3, 4], "MSE"), expected)
        with self.assertRaises(ValueError):
            f(p, torch.ones_like(p), [3, 4])

    def test_gradient_formula(self):
        s = torch.tensor([.3, -.8, .5, .7], dtype=torch.double, requires_grad=True)
        y = torch.tensor([.7, -.1, .9, .3], dtype=torch.double)
        loss = SCOPE["daily_loss"](s, y, [4])
        u = s-s.mean()
        v = (y-y.mean())/y.std(unbiased=False)
        q = (u.square().mean()+1e-8).sqrt()
        expected = -(v-(1-loss)*u/q)/(len(y)*q)
        torch.testing.assert_close(torch.autograd.grad(loss, s)[0], expected)

    def test_all_saved_parameters_and_batch_boundaries(self):
        x = torch.randn(9, RUN["length"], len(RUN["channels"]))
        self.assertEqual(len(self.models), len(RUN["specs"])*len(RUN["seeds"]))
        with torch.no_grad():
            for (name, seed), m in self.models.items():
                with self.subTest(name=name, seed=seed):
                    a = m(x, [4, 5])
                    b = torch.cat([m(x[:4], [4]), m(x[4:], [5])])
                    torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-6)
                    self.assertEqual(sum(p.numel() for p in m.parameters()), RUN["params"][name])

    def test_reordering_and_restoring_rows(self):
        model = self.models["GRU_CS", RUN["seeds"][0]]
        x = torch.randn(9, RUN["length"], len(RUN["channels"]))
        parts = [np.arange(4), np.arange(4, 9)]
        normal = SCOPE["predict"](model, x, parts)
        rev = SCOPE["predict"](model, x, [i[::-1] for i in parts[::-1]])
        np.testing.assert_allclose(normal, rev, atol=2e-6)

    def test_position_free_symmetry(self):
        model = self.models["Transformer", RUN["seeds"][0]]
        x = torch.randn(8, RUN["length"], len(RUN["channels"]))
        pos = model.pos.detach().clone()
        self.assertLess(SCOPE["permutation_check"](model, x), 1e-5)
        torch.testing.assert_close(model.pos, pos)


if __name__ == "__main__":
    unittest.main()
