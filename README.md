# AI for Quantitative Finance

用 A 股历史日线，把推荐系统里的特征、排序和离线评估串成一次选股实验。两份中文 Notebook 都保留了代码、图表和运行结果，可以独立运行。

| 逐步运行的课程 | 研究问题 |
|---|---|
| [01 · 从推荐系统到量化选股](lessons/01_learning_to_rank/01_alpha_ranking.ipynb) | 排序损失能改善前 30 名的选股表现吗？ |
| [02 · 多因子挖掘、中性化与有效性检验](lessons/02_factor_research/02_factor_research.ipynb) | 怎样识别重复信号，判断中性化对排名和持仓的影响？ |

## 第一课 · 从推荐系统到量化选股

**如果每天的股票池是一张候选列表，直接训练排序模型，能比先预测收益再选股做得更好吗？**

[打开带输出的 Jupyter Notebook](lessons/01_learning_to_rank/01_alpha_ranking.ipynb)　·　[查看模型对照表](lessons/01_learning_to_rank/results/reference/comparison.csv)　·　[查看交易成本实验](lessons/01_learning_to_rank/results/reference/cost_sensitivity.csv)

本课将推荐系统中的 query、item、relevance 和 Top-K 对应到交易日、历史股票池、未来相对收益等级和目标持仓。以 A 股真实历史日线为输入，逐格完成一次可检查的样本外实验。模型、排序损失和持仓模拟的完整代码都在 Notebook 里，CPU 即可运行。

| 从哪一节开始 | 可以回答的问题 |
|---|---|
| 01—03 · 行情与因子 | 如何读日线二进制文件，恢复历史成分，计算动量、波动、量比等十个特征？ |
| 04—06 · 样本与评价 | 为什么今天收盘后的信号要用明天的开盘价？怎样按日期分组和清除跨界标签？ |
| 07—08 · 排序模型 | 如何手写 RankNet 梯度？如何分别向 LightGBM 和 XGBoost 提交 group 与 qid？ |
| 09—11 · 样本外回测 | 为什么全榜最佳可能输在榜首？停牌、价格跳空、持仓漂移、费用怎样改变结果？ |
| 12—14 · 研究复盘 | 如何用成本压力测试、配对分块自助法和自动化断言检验结论？ |

### 在本机运行

以下命令适用于 macOS 与 Linux，实测 CPython 3.12。在 macOS 上，若加载 LightGBM 或 XGBoost 提示缺少 `libomp.dylib`，可先运行 `brew install libomp`。Windows 下把激活环境的一行改为 `.venv\Scripts\Activate.ps1`。

```bash
git clone https://github.com/edward200112/AI-for-Quantitative-Finance.git
cd AI-for-Quantitative-Finance
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab lessons/01_learning_to_rank/01_alpha_ranking.ipynb
```

用当前虚拟环境的内核执行 **Restart Kernel and Run All Cells**。首次运行自动下载约 241 MB 的 [Qlib v3 中国日线快照](https://github.com/SunsetWolf/qlib_dataset/releases/tag/v3)，校验文件后缓存。断网重试会尝试续传。也可提前将 [原始 ZIP](https://github.com/SunsetWolf/qlib_dataset/releases/download/v3/qlib_data_cn_1d_latest.zip) 放在 `lessons/01_learning_to_rank/.cache/`，或用环境变量 `LTR_CACHE` 指定文件所在目录。无需证券账户、API Key 或 pyqlib。

[运行清单](lessons/01_learning_to_rank/results/reference/run.json) 记录文件指纹、依赖版本、时间边界和模型轮次。原始日线不随仓库分发。默认执行会重写 `results/reference/`，改模型时请先改末节的 `RUN_ID`。在课程目录执行时结果会落在本课目录下。不同平台的并行库与浮点运算可能带来小幅差异。

### 读懂这一次实验

用 2009 年预热，2010—2015 年训练，2016—2017 年验证。测试从 2018 年 1 月 3 日开盘计至 2020 年 9 月 25 日开盘。每 5 个交易日计划调仓一次，候选少于 60 只时维持原仓。收盘打分，次日开盘按 Top 30 等权尝试成交。等权基准持有全部当期合格候选。参考运行训练 289,661 行，共 127 个测试信号日，其中 126 期可计算配对 Rank IC。

| 模型 | 平均 Rank IC | NDCG@30 | 每边 10 bp 累计净收益 | 每边 20 bp 累计净收益 | 10 bp 最大回撤 |
|---|---:|---:|---:|---:|---:|
| 候选池等权 | — | — | 10.08% | 9.31% | −33.78% |
| LightGBM 回归 | 0.02554 | 0.3797 | 11.05% | −8.00% | −34.43% |
| XGBoost 回归 | 0.02278 | 0.3795 | 3.87% | −13.90% | −34.92% |
| 线性 RankNet | 0.01881 | 0.3469 | 4.51% | −16.20% | −37.25% |
| XGBoost 排序 | 0.00153 | 0.3880 | 17.88% | 1.07% | −35.11% |
| LightGBM 排序 | 0.00645 | 0.3911 | 22.12% | 5.41% | −36.05% |

![各模型在相同成交与费用假设下的净值和回撤](lessons/01_learning_to_rank/results/reference/performance.png)

在这份样本中，LightGBM 回归的全榜相关性最高，排序版的榜首质量更高。每边成本提高到 20 bp 后，两种排序组合均落后于等权。两种排序模型在验证期的平均 Rank IC 均为负。读结果时请同时看 [分期 IC](lessons/01_learning_to_rank/results/reference/rank_ic.csv)、[验证曲线数据](lessons/01_learning_to_rank/results/reference/validation.csv) 和 [净值序列](lessons/01_learning_to_rank/results/reference/nav.csv)。

**数据边界**　成分记录早于行情结束，使用二者交集。快照相较 XSHG 日历缺了 48 个交易日，还有两个日历内日期缺全部成分股收盘价。保留日期和缺失值，训练和评测分别处理可观察标签，成交回放不提前过滤未来停牌。对无开盘价的旧仓冻结并按前值估计，最长冻结达 194 日。历史成分、涨跌停代理、碎股成交与费率均为教学近似，回测不能证明稳定获利。

[微软排序综述](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/) 解释了 RankNet 到 LambdaMART 的演进。[横截面学习排序研究](https://arxiv.org/abs/2012.07149) 提供金融场景的研究背景。可结合 [LightGBM 文档](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRanker.html) 和 [XGBoost 文档](https://xgboost.readthedocs.io/en/release_3.1.0/tutorials/learning_to_rank.html) 对照第 8 节。

## 第二课 · 多因子挖掘、中性化与有效性检验

**如果打分已经和风险暴露零相关，买入前 30 名，持仓还会偏向某类股票吗？**

[打开带输出的 Jupyter Notebook](lessons/02_factor_research/02_factor_research.ipynb)　·　[查看运行参数](lessons/02_factor_research/results/reference/run.json)　·　[下载逐期 IC](lessons/02_factor_research/results/reference/ic_path.csv)

沿用第一课的 Python 环境和行情缓存。新建环境时按上文安装依赖，在仓库根目录运行下面的命令即可单独打开第二课。

```bash
python -m jupyterlab lessons/02_factor_research/02_factor_research.ipynb
```

| 章节 | 动手实验 | 可核对的结果 |
|---|---|---|
| 01—03 | 写出 12 个量价因子，在相同的历史股票池上生成五日标签 | [候选与样本](lessons/02_factor_research/results/reference/run.json) |
| 04—06 | 用 6 只股票手算行业与市值中性化，用真实行情检验回归残差 | [风险暴露](lessons/02_factor_research/results/reference/exposures.csv) |
| 07—09 | 从分层收益和 Rank IC 出发，计算 HAC 标准误和 BY 多重检验校正 | [单因子检验](lessons/02_factor_research/results/reference/discovery.csv) · [五分组收益](lessons/02_factor_research/results/reference/quintiles.csv) |
| 10—11 | 去掉重复信息，在验证期比较等权与收缩协方差加权，再冻结权重 | [因子相关性](lessons/02_factor_research/results/reference/overlap.csv) · [权重](lessons/02_factor_research/results/reference/weights.csv) |
| 12—14 | 从分数转成持仓，回放成交、调整费率，逐个删除因子以诊断失效原因 | [样本外 IC](lessons/02_factor_research/results/reference/holdout.csv) · [回测](lessons/02_factor_research/results/reference/performance.csv) · [删除实验](lessons/02_factor_research/results/reference/omission.csv) |

行情快照缺少逐日行业和市值。第 5 节用教学样本演示这两类数据的回归和按信息可用时间匹配。真实行情实验控制历史中证 100 成员标记、对数波动率和市场 β。计算这些变量需要额外的历史数据，合格股票池和第一课略有差异。

### 从发现期到样本外

2010—2015 年的 12 个候选中，6 个通过单项 5% 检验，BY 校正后有 3 个通过。其中 5 日收益和 5 日日内平均收益的平均绝对秩相关达到 0.894。第 10 节单独研究组合构造，按信号强度和相似度选出 4 个候选。2016—2017 年验证期选出收缩方案，最终 3 个因子的权重非零。

下表汇总 2018 年 1 月 3 日至 2020 年 9 月 25 日的样本外表现。两种合成分数使用相同因子、方向和权重。每 5 个交易日计划调仓，按次日开盘价模拟成交。平均 Rank IC 来自 126 个可评分截面。

| 组合 | 平均 Rank IC | 不计费累计收益 | 每边 10 bp 累计净收益 | 每次双边成交比例 |
|---|---:|---:|---:|---:|
| 合格候选等权 | — | 10.92% | 10.14% | 5.53% |
| 单因子 `pv20` 中性化后反向打分 | 0.02891 | 32.40% | 17.97% | 90.82% |
| 多因子合成 | 0.02717 | 31.62% | 11.37% | 131.41% |
| 多因子中性化后合成 | 0.01775 | 19.99% | 1.69% | 130.22% |

![第二课的净值和交易成本敏感性](lessons/02_factor_research/results/reference/performance.png)

中性化后，合成分数与三个控制项的线性相关接近零。但取前 30 名等权时，中证 100 成员占比相对合格候选池仍平均偏离 6.72 个百分点（取绝对值）。同时，平均 Rank IC 的 95% HAC 区间为 [−0.00525, 0.04076]，包含零。建议把[分期表现](lessons/02_factor_research/results/reference/signed_ic.csv)和[费用敏感性](lessons/02_factor_research/results/reference/cost_sensitivity.csv)一起读，分别检查因子衰减和换手。

## 验证两课的实现

在仓库根目录运行离线测试。测试读取 Notebook 内的函数和已提交的结果表，核对交易日对齐、标签跨界、资金守恒、停牌处理、信息可用时间、残差正交性、缺失日期下的 HAC 估计、多重检验和净值计算。

```bash
python -m unittest discover -s tests -v
```
