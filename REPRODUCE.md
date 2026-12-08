# 技术报告复核

主情景使用 2020-01-23 形成的固定候选池，调仓目标 20 只，单边交易费用 15 bp，按 2023-01-01 划分前后段。最后一个信号截面为 2025-09-30，只用于确定 2025-10-09 的终点计价。程序按历史数据和股票代码排序，没有随机抽样或随机种子。

| 数据批次 | 基础行情和估值齐全 | 两因子净年化 | 五因子净年化 |
| --- | ---: | ---: | ---: |
| 论文原始批次 | 7,860 / 8,274 | 10.28% | 8.11% |
| README 所记录的补采批次 | 8,274 / 8,274 | 10.22% | 7.54% |

## 使用原批次复现包

教学复核包 `paper-replay.zip` 包含本报告实际用到的最小历史字段、原批次覆盖审计以及对应脚本。历史行情与课程面板的最小切片限课程复核，分发前须确认数据使用权限。

解压后进入解压目录。复核过的环境为 macOS ARM64、Python 3.14.7，精确依赖版本见包内 `requirements-replay.txt`。

```sh
shasum -a 256 -c INPUTS.sha256
python3 -m pip install -r requirements-replay.txt
python3 study.py
python3 report_assets.py
shasum -a 256 -c REFERENCE-OUTPUTS.sha256
```

`INPUTS.sha256` 核对输入，`REFERENCE-OUTPUTS.sha256` 核对生成产物。依赖已安装后，回放过程无需连接行情接口。不同系统或数值库可能在浮点末位产生差异，可先核对 `results/study/exhibits/tables.json` 的报告精度指标，再查看逐期 CSV。

- `summary.csv`、`daily.csv` 和 `attribution.csv` 对应回测汇总、日净值和收益分解。
- `factor_correlations.csv`、`factor_vif.csv` 和 `portfolio_exposures.csv` 对应新增诊断。最后一份还保留了各月实际股票权重和因子覆盖权重之和。
- `amount_overlap.csv`、`capacity.csv` 和 `exhibits/tables.json` 对应成交额核验、逐单容量代理和报告的计算表。

## 从接口重新取数

从公开仓库获取代码，按 [README](README.md) 的版本和文件校验值准备原始课程面板，再运行 `acquire.py`、`study.py` 和 `report_assets.py`。供应商补齐缺口会改变共同打分截面。对照两个批次时先检查覆盖，再比较收益和持仓。
