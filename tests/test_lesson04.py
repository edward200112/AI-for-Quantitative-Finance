"""第四课的交易决策、现金守恒和回放结果测试，离线运行。"""
import ast
import itertools
import json
from pathlib import Path
import unittest

import nbformat
import numpy as np
import pandas as pd

LESSONS = Path(__file__).resolve().parents[1] / 'lessons'
HERE = LESSONS / '04_portfolio_turnover'
PREV = LESSONS / '03_sequence_alpha' / 'results' / 'reference'
OUT = HERE / 'results' / 'reference'
RUN = json.loads((OUT / 'run.json').read_text(encoding='utf-8'))
NB = nbformat.read(HERE / '04_portfolio_turnover.ipynb', as_version=4)
scope = dict(np=np, pd=pd)
tags = {'stream', 'buffer', 'smoothing', 'policy', 'market', 'engine', 'metrics',
        'selection', 'ablation', 'attribution', 'bootstrap', 'budget'}
for cell in NB.cells:
    labels = set(cell.metadata.get('tags', []))
    if labels & tags:
        exec(compile(cell.source, cell.id, 'exec'), scope)
    if 'frozen' in labels:
        # 这里只需要标准化。模型和行情的重建由完整 Notebook 执行。
        func = next(node for node in ast.parse(cell.source).body
                    if isinstance(node, ast.FunctionDef) and node.name == 'standard')
        exec(compile(ast.Module(body=[func], type_ignores=[]), cell.id, 'exec'), scope)


def table(name, folder=OUT):
    return pd.read_csv(folder / f'{name}.csv', index_col=0)


def flat_market():
    d = pd.bdate_range('2021-01-04', periods=8)
    return pd.DataFrame(10., index=d, columns=list('ABC'))


class Lesson04Policy(unittest.TestCase):
    def test_buffer_boundary_and_ties(self):
        q = np.array([1., 1., .6, .5])
        old = np.array([0., 0., .4, .5])
        pick = scope['decide']
        np.testing.assert_array_equal(pick(q, old, 2, 0, 0.)[0], [0, 1])
        ids, locked, _ = pick(q, old, 2, 1, 0.)
        np.testing.assert_array_equal(ids, [2, 0])
        np.testing.assert_array_equal(locked, [False, False, True, False])
        # 受阻旧股过多时，最多锁定 k 名。
        np.testing.assert_array_equal(pick(q, np.full(4, .25), 2, 2, 0.)[0], [0, 1])

    def test_exact_l1_optimum_including_partial_positions(self):
        rng = np.random.default_rng(422)
        for width, lam in itertools.product([0, 1, 3], [0., .2, .75]):
            for _ in range(12):
                q = rng.normal(size=7)
                u = rng.dirichlet(np.ones(7))
                u[rng.choice(7, 3, replace=False)] = 0.
                ids, locked, priority = scope['decide'](q, u, 3, width, lam)
                np.testing.assert_allclose(priority-q, 2*lam*np.minimum(3*u, 1))
                self.assertTrue(set(np.flatnonzero(locked)).issubset(ids))
                self.assertEqual(len(set(ids)), 3)

                def utility(subset):
                    w = np.zeros(7)
                    w[list(subset)] = 1/3
                    return q@w - lam*np.linalg.norm(w-u, 1)

                best = max(utility(c) for c in itertools.combinations(range(7), 3)
                           if set(np.flatnonzero(locked)).issubset(c))
                self.assertAlmostEqual(utility(ids), best)

    def test_ema_by_identifier_gap_and_reentry(self):
        all_ids = np.arange(3)
        events = [(0, all_ids, np.array([0., 3., -1.])),
                  (10, np.array([2, 0]), np.array([1., 2.])),
                  (15, all_ids, np.array([-2., 1., .3]))]
        standard = scope['standard']
        tape = scope['smooth'](events, 3, .5, 5)
        # 两个计划间隔后，历史权重 0.25。第 1 列重新入池，直接用当前分。
        prev = .25*standard(events[0][2])[[2, 0]]+.75*standard(events[1][2])
        now = standard(events[2][2])
        now[[2, 0]] = .5*now[[2, 0]]+.5*prev
        np.testing.assert_allclose(tape[15][1], standard(now), atol=1e-12)
        np.testing.assert_allclose(tape[10][1], standard(prev))
        instant = scope['smooth'](events, 3, 1., 5)
        np.testing.assert_allclose(instant[15][1], standard(events[2][2]))
        with self.assertRaises(ValueError):
            scope['smooth'](events[::-1], 3, .5, 5)

    def test_irregular_trading_and_stale_positions(self):
        op = flat_market()
        cl = op.copy()
        op.iloc[3, 0] = np.nan
        op.iloc[3, 1] = 11.
        market = scope['market_inputs'](op, cl)
        idx = np.arange(3)
        tape = {0:(idx, np.array([3., 2., 1.])), 2:(idx, np.array([1., 3., 2.])),
                4:(idx, np.array([2., 1., 3.]))}
        # 原仓 A 卖不掉，目标 B 买不到。下一期 A 排名第 2，应享受缓冲。
        book, t = scope['replay'](market, tape, 1, 2, 1, 0., .001)
        np.testing.assert_array_equal(t.index, op.index[[1, 3, 5]])
        np.testing.assert_array_equal(t.locked, [0, 0, 1])
        self.assertEqual(t.blocked_sell.iloc[1], 1)
        self.assertEqual(t.blocked_buy.iloc[1], 1)
        self.assertEqual(book.stale.max(), 1)
        np.testing.assert_allclose(t.turnover.iloc[1:], 0., atol=1e-12)
        np.testing.assert_allclose(book.nav, 1/1.001)

    def test_open_cannot_change_precommitted_target(self):
        op = flat_market()
        prices = op.copy()
        changed = op.copy()
        changed.iloc[3:, :2] = [11., 8.]
        tape = {0:(np.arange(3), np.array([3., 2., 1.])),
                2:(np.arange(3), np.array([1., 3., 4.]))}
        f = lambda x: scope['replay'](scope['market_inputs'](x, prices), tape, 2, 2, 0, .25, .001)
        a, t = f(op)
        b, u = f(changed)
        pd.testing.assert_frame_equal(a.iloc[:2], b.iloc[:2])
        cols = ['kept','locked','planned','score','top_score']
        pd.testing.assert_frame_equal(t[cols], u[cols])
        self.assertNotAlmostEqual(t.before.iloc[1], u.before.iloc[1])

    def test_budget_cash_conservation_and_limits(self):
        value = np.array([.7,.2,0.])
        desired = np.array([.2,0.,.8])
        mask = np.ones(3, dtype=bool)
        for remaining in [0., .0002, .02]:
            v, cash, buy, sell, scale = scope['execute_order'](
                value,.1,desired,mask,mask,.001,remaining)
            bill = (buy+sell)*.001
            self.assertLessEqual(bill, remaining+1e-12)
            self.assertAlmostEqual(v.sum()+cash+bill, 1.)
            self.assertGreaterEqual(cash, -1e-12)
            self.assertTrue(0. <= scale <= 1.)
            if not remaining:
                np.testing.assert_allclose(v, value)
                self.assertEqual(cash, .1)

    def test_shadow_account_only_uses_past(self):
        dates = pd.bdate_range('2020-01-01', periods=6)
        base = pd.DataFrame({'cost':[2., 0., 5., 0., 100.]}, index=dates[1:])
        cap = scope['budget_limits'](base, [(i,None,None) for i in [0,2,4]], dates)
        self.assertEqual(list(cap.values()), [0., 1., 3.5])

    def test_validation_constraints_and_fallback(self):
        grid = pd.DataFrame([
            (0, .5, .7, .30, .30, .04, 8.),
            (5, .6, .3, .25, .44, .03, .2),
            (8, .6, .2, .50, .39, .06, .8),
            (9, .3, .2, .55, .60, .09, .9)
        ], columns=['buffer','alpha','penalty','fee_ratio','turn_ratio','fees','sharpe'])
        self.assertEqual(scope['select_policy'](grid,.45), ((5,.6,.3),1))
        self.assertEqual(scope['select_policy'](grid,.15), ((5,.6,.3),0))

    def test_paired_resampling(self):
        x = pd.Series(np.random.default_rng(3).normal(size=90))
        stat = scope['paired_interval'](x,x,20,reps=201)
        self.assertEqual((stat['delta'],stat['low'],stat['high']), (0.,0.,0.))
        with self.assertRaises(ValueError):
            scope['paired_interval'](x,x.iloc[::-1],20)


class Lesson04Archive(unittest.TestCase):
    def test_execution(self):
        nbformat.validate(NB)
        code = [c for c in NB.cells if c.cell_type=='code']
        self.assertEqual([c.execution_count for c in code], list(range(1,len(code)+1)))
        outputs = [o for c in code for o in c.outputs]
        self.assertFalse(any(o.output_type=='error' for o in outputs))
        self.assertGreaterEqual(sum('image/png' in o.get('data',{}) for o in outputs), 5)

    def test_frozen_selection(self):
        v = pd.read_csv(OUT/'validation.csv')
        names = ['buffer','alpha','penalty']
        self.assertEqual(len(v.drop_duplicates(names)),64)
        lock,n = scope['select_policy'](v,RUN['validation_limit'])
        self.assertEqual(n,RUN['validation_feasible'])
        self.assertEqual(lock,tuple(RUN['locked'][k] for k in names))
        self.assertLess(RUN['validation_end'],RUN['test_start'])
        self.assertEqual(len(RUN['policies']),8)

    def test_previous_nav_and_transfer(self):
        nav = table('nav')
        prev = table('nav',PREV)
        pd.testing.assert_index_equal(nav.index,prev.index)
        np.testing.assert_allclose(nav.TopK,prev[RUN['primary']],atol=1e-9)
        old = table('performance',PREV)
        summary = table('transfer_summary')
        np.testing.assert_allclose(summary.sr_old,old.loc[summary.index,'Sharpe'],atol=1e-8)
        np.testing.assert_allclose(summary.cut,1-summary.fee_new/summary.fee_old)

    def test_daily_fills_and_budget(self):
        orders = pd.read_csv(OUT/'orders.csv')
        perf = table('performance')
        nav = table('nav')
        f = RUN['fee_per_side']
        np.testing.assert_allclose((orders.buy+orders.sell)*f,orders.cost,atol=1e-11)
        np.testing.assert_allclose((orders.buy+orders.sell)/orders.before,orders.turnover,atol=1e-10)
        for name,part in orders.groupby('policy'):
            self.assertEqual(len(part),RUN['test_decisions'])
            self.assertTrue((part.signal<part.date).all())
            if name=='Budget':
                self.assertTrue((part.cost.cumsum()<=np.maximum(part.budget,part.cost.iloc[0])+1e-10).all())
            else:
                self.assertAlmostEqual(part.cost.sum(),perf.loc[name,'fees'])
                self.assertAlmostEqual(part.turnover.mean(),perf.loc[name,'turnover'])
                self.assertAlmostEqual(nav[name].iloc[-1]-1,perf.loc[name,'net'])
        np.testing.assert_allclose(perf.fee_cut,1-perf.fees/perf.fees.TopK)

    def test_attribution_returns_and_fee_grid(self):
        perf = table('performance')
        decomp = table('attribution')
        np.testing.assert_allclose(np.log1p(perf.net),decomp.net_log,atol=1e-10)
        np.testing.assert_allclose(decomp.delta_path+decomp.delta_fee,decomp.delta_net,atol=1e-10)
        fee = pd.read_csv(OUT/'cost_sensitivity.csv')
        pivot = fee.pivot(index='bp',columns='policy',values='net')
        np.testing.assert_allclose(pivot.loc[10,perf.index],perf.net)
        annual = pd.read_csv(OUT/'annual.csv')
        by_year = (annual.return_net+1).groupby(annual.policy).prod()-1
        np.testing.assert_allclose(by_year.loc[perf.index],perf.net,atol=1e-10)


if __name__ == '__main__':
    unittest.main()
