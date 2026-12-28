"""读取随课 Notebook 内的函数，使用小型确定性样本离线验证。"""
from pathlib import Path
import json
import unittest
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata
import nbformat

DIR = Path(__file__).resolve().parents[1] / 'lessons' / '01_learning_to_rank'
NB = nbformat.read(DIR / '01_alpha_ranking.ipynb', as_version=4)
# 只执行标记为纯函数定义的单元，不下载行情，也不加载模型或训练。
tags = {'features','labels','split','metrics','ranknet','portfolio','accounting','stats'}
ns = dict(np=np, pd=pd, expit=expit, rankdata=rankdata, SEED=2027, K=1, FEE=.001)
for cell in NB.cells:
    if tags.intersection(cell.metadata.get('tags', [])):
        exec(compile(cell.source, cell.id, 'exec'), ns)


class Lesson01(unittest.TestCase):
    def test_notebook_complete(self):
        nbformat.validate(NB)
        code = [c for c in NB.cells if c.cell_type == 'code']
        self.assertEqual([c.execution_count for c in code], list(range(1,len(code)+1)))
        for cell in code:
            self.assertFalse(any(o.output_type == 'error' for o in cell.outputs))
        self.assertGreaterEqual(sum('image/png' in o.get('data',{}) for c in code for o in c.outputs), 4)

    def test_label_uses_calendar_not_next_available_price(self):
        d = pd.bdate_range('2020-01-02', periods=9)
        prices = pd.DataFrame({'A':[10,12,13,14,15,16,18,10,12],
                               'B':[9,9,10,11,9,8,np.nan,10,12]},index=d)
        f = {'signal':prices.fillna(0)}
        x = ns['make_panel'](f,prices.notna(),prices,5)
        self.assertAlmostEqual(x.ret.iloc[0],18/12-1)
        self.assertEqual(x.exit.iloc[0],d[6])
        self.assertTrue(pd.isna(x.ret.iloc[1]))
        self.assertEqual(x.asset.iloc[1],'B')
        self.assertEqual(x.date.iloc[1],d[0])

    def test_no_labels_across_boundary(self):
        dates = pd.bdate_range('2020-01-02',periods=28)
        x = pd.DataFrame({'date':dates.repeat(2),'asset':['A','B']*len(dates),
                          'exit':dates.to_series().shift(-6).repeat(2).to_numpy()})
        s = ns['section'](x,dates,dates[0],dates[17],1,5)
        self.assertEqual(s.exit.max(),dates[16])
        self.assertEqual(s.date.max(),dates[10])
        self.assertEqual(len(s),22)

    def test_rank_metrics(self):
        self.assertAlmostEqual(ns['ndcg']([0,1,4],[0,1,4],3),1)
        self.assertAlmostEqual(ns['rank_ic']([1,1,2],[2,2,1]),-1)
        self.assertTrue(np.isnan(ns['rank_ic']([1,1],[2,3])))

    def test_pairs_do_not_cross_dates(self):
        x = pd.DataFrame({'date':[1,1,2,2],'signal':[0,1,1000,1001],'target':[0,1,4,1]})
        dif = ns['pair_differences'](x,['signal'],pairs_per_day=10)
        np.testing.assert_array_equal(dif.ravel(),[1.]*10+[-1.]*10)
        loss,grad = ns['pair_loss_grad'](np.zeros(1),np.array([[.6]]))
        self.assertAlmostEqual(loss,np.log(2))
        self.assertAlmostEqual(grad[0],-.3)

    def test_score_to_order(self):
        dates = pd.bdate_range('2020-01-02',periods=8)
        scores = pd.DataFrame({'date':[dates[0]]*2,'asset':['A','B'],'s':[0,1]})
        plan = ns['schedule'](scores,dates,pd.Index(['A','B']),'s',1,5)
        self.assertEqual(list(plan),[1])
        np.testing.assert_array_equal(plan[1],[0,1])

    def test_money_and_drift(self):
        can = np.ones(2,dtype=bool)
        value,cash,amount = ns['trade'](np.zeros(2),1.,np.array([1.,0.]),can,can,.001)
        self.assertAlmostEqual(value[0],1/1.001)
        self.assertAlmostEqual(value.sum()+cash+.001*amount,1.)
        _,_,amount = ns['trade'](np.array([.55,.45]),0.,np.array([.5,.5]),can,can,0)
        self.assertAlmostEqual(amount,.10)

    def test_suspension_is_marked_and_resumed(self):
        days = pd.bdate_range('2020-01-02',periods=5)
        op = pd.DataFrame({'A':[1.,1.,np.nan,1.03,1.04]},index=days)
        book = ns['simulate']({1:np.array([1.])},ns['market_arrays'](op,op),3,fee=0.)
        np.testing.assert_allclose(book.nav,[1.,1.,1.03,1.04])
        self.assertEqual(book.stale_days.max(),1)
        self.assertAlmostEqual((1+ns['daily_returns'](book)).prod(),1.04)

    def test_limit_proxy_does_not_rescale_into_other_names(self):
        days = pd.bdate_range('2020-01-02',periods=4)
        op = pd.DataFrame({'A':[1.,1.1,1.2,1.3],'B':[1.,1.,1.,1.]},index=days)
        book = ns['simulate']({1:np.array([.5,.5])},ns['market_arrays'](op,op),2,fee=0.)
        self.assertAlmostEqual(book.cash_weight.iloc[0],.5)
        self.assertAlmostEqual(book.nav.iloc[-1],1.)
        self.assertEqual(book.blocked_targets.sum(),1)

    def test_exported_results_match_nav(self):
        folder = DIR / 'results' / 'reference'
        r = json.loads((folder/'run.json').read_text(encoding='utf8'))
        nav = pd.read_csv(folder/'nav.csv',index_col=0)
        cost = pd.read_csv(folder/'cost_sensitivity.csv',index_col=0)
        scores = pd.read_csv(folder/'comparison.csv',index_col=0)
        self.assertEqual(r['test_end'],nav.index[-1])
        np.testing.assert_allclose(nav.iloc[-1]-1,cost.loc[10],atol=2e-8)
        np.testing.assert_allclose(nav.iloc[-1]-1,scores['累计 %']/100,atol=2e-8)


if __name__=='__main__':
    unittest.main()
