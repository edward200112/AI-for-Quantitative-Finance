"""用手算样本核对第二课的函数，再验证导出档案的一致性。离线运行。"""
from pathlib import Path
import unittest
import json
import nbformat
import numpy as np
import pandas as pd
from scipy.stats import norm, false_discovery_control, rankdata

DIR = Path(__file__).resolve().parents[1] / 'lessons' / '02_factor_research'
OUT = DIR / 'results' / 'reference'
NB = nbformat.read(DIR / '02_factor_research.ipynb', as_version=4)
fn = dict(np=np, pd=pd, norm=norm, rankdata=rankdata)
tags = {'mine','panel','preprocess','project','asof','neutral','ic','hac','fdr','select','blend','targets'}
for cell in NB.cells:
    if tags.intersection(cell.metadata.get('tags', [])):
        exec(compile(cell.source, cell.id, 'exec'), fn)


class Lesson02(unittest.TestCase):
    def test_executed(self):
        nbformat.validate(NB)
        code = [c for c in NB.cells if c.cell_type == 'code']
        self.assertEqual([c.execution_count for c in code],list(range(1,len(code)+1)))
        outputs = [o for c in code for o in c.outputs]
        self.assertFalse(any(o.output_type=='error' for o in outputs))
        self.assertGreaterEqual(sum('image/png' in o.get('data',{}) for o in outputs),5)

    def test_information_arrival(self):
        t = pd.date_range('2019-01-01',periods=4)
        events = pd.DataFrame({'asset':['A']*4,'signal_at':t})
        snap = pd.DataFrame({'asset':['A','A'],'effective_at':t[[1,2]],
                             'available_at':t[[0,3]],'industry':['old','new']})
        which = fn['asof_controls'](events,snap).industry.tolist()
        self.assertTrue(pd.isna(which[0]))
        self.assertEqual(which[1:],['old','old','new'])

    def test_market_beta_uses_paired_days(self):
        # 两只股票构成市场均值，另有 60 只复制市场。第一只理论 beta 为 1.5。
        d = pd.bdate_range('2010-01-04',periods=90)
        m = np.random.default_rng(3).normal(0,.004,len(d))
        betas = np.r_[1.5,.5,np.ones(60)]
        c = pd.DataFrame(np.cumprod(1+m[:,None]*betas,axis=0),index=d)
        c.iloc[-12,:2] = np.nan
        bars = {k:c for k in ['open','high','low','close','volume']}
        _,ctrl = fn['mine'](bars,c.notna(),c*0)
        self.assertAlmostEqual(ctrl['beta'].iloc[-1,0],1.5,places=8)
        self.assertAlmostEqual(ctrl['beta'].iloc[-1,1],.5,places=8)

    def test_date_gap_and_unknown_returns(self):
        d = pd.bdate_range('2019-01-01',periods=25)
        o = pd.DataFrame({'A':10.+np.arange(len(d)),'B':20.+np.arange(len(d))},index=d)
        eligible = o.notna()
        o.iloc[6,0] = np.nan
        b = dict(open=o,close=o,volume=o)
        rows = fn['samples'](b,eligible,{'f':o},{'z':o},d[:1],5,2)
        self.assertEqual(len(rows),2)
        self.assertEqual(rows.exit.iloc[0],d[6])
        self.assertTrue(pd.isna(rows.y.iloc[0]))
        self.assertAlmostEqual(rows.y.iloc[1],26/21-1)

    def test_projection_and_constant_column(self):
        x = np.array([1.,2.,3.,4.,100.])
        self.assertAlmostEqual(fn['winsor'](x)[-1],7.4478)
        np.testing.assert_array_equal(fn['standard'](np.ones(4)),0)
        X = np.column_stack([np.ones(5),x,x])
        e,_,rank = fn['residual'](X,np.arange(5.))
        self.assertEqual(rank,2)
        np.testing.assert_allclose(X.T@e,0,atol=1e-9)

    def test_sector_and_cap(self):
        frame = pd.DataFrame({'industry':['A']*3+['B']*3,'market_cap':np.exp([1.,2.,3.]*2)})
        X = fn['industry_size_exposure'](frame)
        e,b,_ = fn['residual'](X,[3,4,5,9,8,13])
        self.assertAlmostEqual(b[-1],1.5)
        self.assertAlmostEqual(e[:3].mean(),0.)
        self.assertAlmostEqual(e[3:].mean(),0.)

    def test_future_labels_do_not_change_scores(self):
        rng = np.random.default_rng(128)
        a = pd.DataFrame(rng.normal(size=(64,4)),columns=['f','z1','z2','y'])
        a['date'] = np.repeat([1,2],32)
        first = fn['transform'](a,['f'],['z1','z2'])
        a['y'] = np.nan
        second = fn['transform'](a,['f'],['z1','z2'])
        np.testing.assert_allclose(first['neutral'],second['neutral'])
        self.assertLess(first['audit'].max_error.max(),1e-10)

    def test_hac_handles_missing_date(self):
        # 均值为 0，中心化贡献为 [1,0,-1,2,-2]；一阶积和为 -6
        a = np.array([1.,np.nan,-1.,2.,-2.])
        self.assertAlmostEqual(fn['hac_mean'](a,1)['se'],np.sqrt(10-6)/4)
        self.assertAlmostEqual(fn['hac_mean'](a,0)['se'],np.sqrt(10)/4)
        self.assertNotAlmostEqual(fn['hac_mean'](a,1)['se'],fn['hac_mean'](a[np.isfinite(a)],1)['se'])

    def test_by_comparison(self):
        p = np.array([.9,.1,.044,.01,.9,.0005])
        np.testing.assert_allclose(fn['by_adjust'](p),false_discovery_control(p,method='by'))

    def test_correlation_screen(self):
        names = list('abc')
        table = pd.DataFrame({'abs_z':[3,2,1]},index=names)
        mat = pd.DataFrame([[1,.9,.1],[.9,1,.1],[.1,.1,1]],index=names,columns=names)
        kept,_ = fn['pick'](table,mat,threshold=.7)
        self.assertEqual(kept,['a','c'])

    def test_exported_run(self):
        info = json.loads((OUT/'run.json').read_text(encoding='utf8'))
        read = lambda key:pd.read_csv(OUT/(key+'.csv'),index_col=0)
        nav,perf = read('nav'),read('performance')
        self.assertEqual(nav.index[-1],info['last_mark'])
        np.testing.assert_allclose(100*(nav.iloc[-1]-1),perf['累计 %'],atol=2e-7)
        np.testing.assert_allclose(nav.iloc[-1]-1,read('cost_sensitivity').loc[10],atol=2e-8)
        self.assertAlmostEqual(sum(abs(v) for v in info['signed_weights'].values()),1.)
        self.assertEqual(info['strategy'],read('validation').ic.idxmax())
        paths = read('ic_path')
        self.assertEqual(len(paths),info['coverage']['test']['scheduled'])
        self.assertAlmostEqual(read('holdout').loc['NeutralMix','ic'],paths.NeutralMix.mean(),places=7)
        self.assertLess(read('exposures').loc['NeutralMix','max_score_corr'],1e-8)


if __name__ == '__main__':
    unittest.main()
