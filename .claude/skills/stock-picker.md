---
name: stock-picker
description: QV量化价值选股 — 基于《量化价值投资》策略，筛选A股优质标的。支持启动Streamlit页面、调整参数、分析个股。
type: project
---

# Stock Picker — QV量化价值选股

## 项目路径
`/Users/yangping/Documents/量化策略/`

## 核心文件
- `stock_screener.py` — Streamlit 选股页面（主工具）
- `test2.py` — 聚宽版本（备用）
- `debug_data.py` — API 诊断脚本

## Python 环境
- 路径: `/Library/Frameworks/Python.framework/Versions/3.14/bin/python3.14`
- 依赖: `streamlit akshare pandas numpy matplotlib`

## 选股策略概述

### 评分体系 (满分100)
| 模块 | 满分 | 说明 |
|------|------|------|
| 估值 | 40 | PE排名(20)+PB排名(15)+PEG(5) — QV核心：先找便宜 |
| 质量 | 30 | FQ-Score(18)+ROE(6)+现金流(6) — QV核心：再筛质量 |
| 辨识度 | 15 | 营收/利润行业排名 + 业绩确定性 |
| 技术面 | 15 | 均线多头+量价配合+MACD |

### FQ-Score (简化Piotroski F-Score, 0-6)
1. ROE > 0
2. 经营现金流/股 > 0
3. 经营现金流 > EPS（应计质量，防造假）
4. 营收同比 > 0
5. 净利同比 > 0
6. 毛利率环比提升

### 硬性过滤
- 排除ST、退市股
- 排除无营收壳公司
- FQ-Score ≥ 2（防价值陷阱）
- PE ≤ 配置上限（可选）

### 板块识别
AI硬件链、商业航天、涨价线、6G/政策驱动

## 常用操作

### 启动选股页面
```bash
/Library/Frameworks/Python.framework/Versions/3.14/bin/python3.14 -m streamlit run ~/Documents/量化策略/stock_screener.py
```

### 安装/更新依赖
```bash
/Library/Frameworks/Python.framework/Versions/3.14/bin/python3.14 -m pip install streamlit akshare pandas numpy matplotlib
```

### 诊断数据源
```bash
/Library/Frameworks/Python.framework/Versions/3.14/bin/python3.14 ~/Documents/量化策略/debug_data.py
```

### 修改筛选参数
编辑 `stock_screener.py` 中 `DEFAULT_CONFIG` 字典，或通过 UI 侧边栏实时调整

## 数据源限制
- ✅ `stock_yjbb_em` — 东方财富财报（可用）
- ✅ `stock_zh_a_daily` — Sina K线（可用）
- ❌ `push2.eastmoney.com` 系列 — 被系统代理阻断
- PE/PB/价格 均从 Sina K线+财报数据自行计算

## 代理问题
用户系统有代理 127.0.0.1:7890，部分东方财富接口被阻断。如代理恢复正常，可启用 `stock_individual_info_em` 获取更精确的市值/PE数据。
