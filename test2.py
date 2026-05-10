# 导入函数库
from jqdata import *
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# ============================================================
# 核心选股工具 —— 基于「实质量价 + 剪刀差 + 涨价线」策略
#
# 选股逻辑（提取自四篇策略文章）：
#   1. 实质量价：有真实业绩/真实营收 + 量价配合，拒绝纯情绪标的
#   2. 剪刀差：同板块内业绩增速与市值不匹配 → 估值修复空间
#   3. 涨价线：供需缺口+刚性需求驱动涨价，业绩确定性强
#   4. 聚焦方向：AI硬件链 / 商业航天 / 涨价品种 / 6G政策驱动
# ============================================================

# ======================== 配置参数 ========================

SCREEN_CONFIG = {
    # ── 股票池 ──
    'exclude_st': True,            # 排除ST
    'exclude_new_ipo': 60,         # 排除上市不满N天的股票
    'min_market_cap': 20,          # 最低市值（亿），过滤极小微盘

    # ── 实质量价（权重 40%）──
    'revenue_yoy_min': 0,          # 营收同比最低增速（%）
    'profit_yoy_min': -10,         # 净利润同比最低增速（%），允许小幅下滑
    'roe_min': 5,                  # ROE最低要求（%）
    'gross_margin_min': 10,        # 毛利率最低要求（%）
    'ocf_to_np_min': 0.3,          # 经营现金流/净利润 最低要求
    'vol_ratio_min': 0.7,          # 量比最低要求（近5日 vs 20日均量）

    # ── 剪刀差策略（权重 25%）──
    'profit_growth_high': 20,      # 高业绩增速阈值（%）
    'pe_ceiling': 60,              # PE上限
    'peg_max': 1.5,                # PEG上限

    # ── 涨价线（权重 20%）──
    'gross_margin_qoq_min': 0,     # 毛利率环比变化下限（百分点）
    'revenue_qoq_min': 0,          # 营收环比增长下限（%）

    # ── 技术面（权重 15%）──
    'ma_short': 20,                # 短期均线
    'ma_long': 60,                 # 长期均线
    'vol_break_ratio': 1.2,        # 成交量突破倍数

    # ── 输出数量 ──
    'top_n': 50,                   # 最终输出Top N
}


# ======================== 辅助函数 ========================

def get_latest_report_date():
    """获取最新可用财报期"""
    today = datetime.now()
    y, m = today.year, today.month
    if m <= 4:
        return '%dq4' % (y - 1)
    elif m <= 8:
        return '%dq1' % y
    elif m <= 10:
        return '%dq2' % y
    else:
        return '%dq3' % y


def _prev_report_date(stat_date):
    """获取上一报告期"""
    y = int(stat_date[:4])
    q = int(stat_date[-1])
    if q == 1:
        return '%dq4' % (y - 1)
    else:
        return '%dq%d' % (y, q - 1)


def _get_report_periods(stat_date, count):
    """获取最近N个报告期列表"""
    y = int(stat_date[:4])
    q = int(stat_date[-1])
    periods = []
    for _ in range(count):
        periods.append('%dq%d' % (y, q))
        q -= 1
        if q == 0:
            q = 4
            y -= 1
    return periods


def get_stock_universe():
    """获取初始股票池：排除ST、新股"""
    cfg = SCREEN_CONFIG
    all_stocks = list(get_all_securities(['stock']).index)

    # 排除ST
    if cfg['exclude_st']:
        current_dt = datetime.now()
        st_data = get_extras(
            'is_st', all_stocks,
            start_date=(current_dt - timedelta(days=5)).strftime('%Y-%m-%d'),
            end_date=current_dt.strftime('%Y-%m-%d'), df=True
        )
        if not st_data.empty:
            st_stocks = st_data.iloc[-1][st_data.iloc[-1] == True].index.tolist()
            all_stocks = [s for s in all_stocks if s not in st_stocks]

    # 排除上市不满N天的
    if cfg['exclude_new_ipo'] > 0:
        cutoff = (datetime.now() - timedelta(days=cfg['exclude_new_ipo'])).date()
        securities_info = get_all_securities(['stock'])
        all_stocks = [s for s in all_stocks
                      if securities_info.loc[s, 'start_date'] <= cutoff]

    return all_stocks


def classify_industry(stock_list):
    """获取股票行业分类（申万一级）"""
    industry_map = {}
    for s in stock_list:
        try:
            info = get_industry(s, date=datetime.now().strftime('%Y-%m-%d'))
            if info and 'sw_l1' in info:
                industry_map[s] = info['sw_l1']['industry_name']
            else:
                industry_map[s] = '未知'
        except Exception:
            industry_map[s] = '未知'
    return industry_map


# ======================== 板块关键词映射 ========================

# 根据文章提到的三大方向+涨价线，定义板块关键词
SECTOR_KEYWORDS = {
    'AI硬件链': {
        'keywords': ['光模块', '光纤', '光缆', '光通信', '算力', '服务器', '数据中心',
                     'CPO', '铜箔', '电子布', '磷化铟', '存储芯片', '算力租赁',
                     '通信设备', 'IT服务', '计算机设备', '芯片', '半导体'],
        'industries': ['通信', '计算机', '电子'],
    },
    '商业航天': {
        'keywords': ['卫星', '航天', '火箭', '北斗', '导航', '海上发射',
                     '太空', '商业航天', '低轨', '星载', '遥感'],
        'industries': ['国防军工'],
    },
    '涨价线': {
        'keywords': ['存储芯片', '铜箔', '光纤', '电子布', '磷化铟',
                     '氦气', '化工', '有色金属', '稀土', '材料'],
        'industries': ['电子', '有色金属', '基础化工', '石油石化'],
    },
    '6G/政策驱动': {
        'keywords': ['6G', '太赫兹', '毫米波', '通信设备', '天线', '射频'],
        'industries': ['通信', '电子', '国防军工'],
    },
}


def tag_sector(stock, industry_map):
    """给股票打板块标签"""
    ind = industry_map.get(stock, '')
    try:
        name = get_security_info(stock).display_name
    except Exception:
        name = ''
    tags = []
    for sector_name, config in SECTOR_KEYWORDS.items():
        # 行业匹配
        if any(kw in ind for kw in config['industries']):
            tags.append(sector_name)
            continue
        # 关键词匹配
        if any(kw in name for kw in config['keywords']):
            tags.append(sector_name)
    return tags if tags else ['其他']


# ======================== 数据获取 ========================

def fetch_fundamentals(stock_list, stat_date):
    """批量获取财务指标 —— indicator 和 valuation 分开查询，避免联表异常"""
    if not stock_list:
        return pd.DataFrame()

    # ── 财务指标（indicator 表）──
    q_ind = query(
        indicator.code,
        indicator.roe,
        indicator.inc_revenue_year_on_year,
        indicator.inc_net_profit_year_on_year,
        indicator.gross_profit_margin,
        indicator.net_profit_margin,
    ).filter(indicator.code.in_(stock_list))

    df_ind = get_fundamentals(q_ind, statDate=stat_date)
    if df_ind is None or df_ind.empty:
        return pd.DataFrame()
    df_ind = df_ind.set_index('code')

    # ── 估值数据（valuation 表）──
    q_val = query(
        valuation.code,
        valuation.pe_ratio,
        valuation.pb_ratio,
        valuation.market_cap,
        valuation.circulating_market_cap,
    ).filter(valuation.code.in_(stock_list))

    df_val = get_fundamentals(q_val)
    if df_val is not None and not df_val.empty:
        df_val = df_val.set_index('code')
        df_val['market_cap'] = df_val['market_cap'] / 1e8  # 转为亿
        # 合并
        df = df_ind.join(df_val[['pe_ratio', 'pb_ratio', 'market_cap', 'circulating_market_cap']], how='left')
    else:
        df = df_ind
        df['pe_ratio'] = np.nan
        df['pb_ratio'] = np.nan
        df['market_cap'] = np.nan
        df['circulating_market_cap'] = np.nan

    return df


def fetch_cashflow_quality(stock_list, stat_dates):
    """获取经营现金流/净利润 质量指标（TTM：最近4个季度累计）
    net_profit 在 income 表，net_operate_cash_flow 在 cash_flow 表，需分别查询"""
    if not stock_list:
        return pd.DataFrame()

    frames_cf = []
    frames_income = []
    for sd in stat_dates:
        # 经营现金流
        q_cf = query(
            cash_flow.code,
            cash_flow.net_operate_cash_flow,
        ).filter(cash_flow.code.in_(stock_list))
        df_cf = get_fundamentals(q_cf, statDate=sd)
        if df_cf is not None and not df_cf.empty:
            frames_cf.append(df_cf.fillna(0))

        # 净利润
        q_income = query(
            income.code,
            income.net_profit,
        ).filter(income.code.in_(stock_list))
        df_income = get_fundamentals(q_income, statDate=sd)
        if df_income is not None and not df_income.empty:
            frames_income.append(df_income.fillna(0))

    if not frames_cf or not frames_income:
        return pd.DataFrame()

    cf_ttm = pd.concat(frames_cf, ignore_index=True).groupby('code')['net_operate_cash_flow'].sum()
    np_ttm = pd.concat(frames_income, ignore_index=True).groupby('code')['net_profit'].sum()

    combined = pd.DataFrame({
        'net_operate_cash_flow': cf_ttm,
        'net_profit': np_ttm,
    })

    combined['ocf_to_np'] = np.where(
        combined['net_profit'].abs() > 1e6,
        combined['net_operate_cash_flow'] / combined['net_profit'].abs(),
        np.nan
    )
    return combined[['ocf_to_np']]


def fetch_gross_margin_prev(stock_list, prev_date):
    """获取上一期的毛利率，用于环比计算"""
    if not stock_list:
        return pd.DataFrame()

    q = query(
        indicator.code,
        indicator.gross_profit_margin,
    ).filter(indicator.code.in_(stock_list))

    df = get_fundamentals(q, statDate=prev_date)
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.set_index('code')
    df = df.rename(columns={'gross_profit_margin': 'gross_margin_prev'})
    return df


def fetch_technical(stock_list, days=80):
    """批量获取技术指标：均线、成交量、MACD"""
    if not stock_list:
        return pd.DataFrame()

    cfg = SCREEN_CONFIG
    results = {}

    for stock in stock_list:
        try:
            df = attribute_history(stock, days, '1d',
                                   ['close', 'volume', 'high', 'low'], df=True)
            if df is None or len(df) < cfg['ma_long']:
                continue

            close = df['close'].values
            vol = df['volume'].values

            ma20 = np.mean(close[-20:])
            ma60 = np.mean(close[-min(60, len(close)):])
            current_price = close[-1]

            # 均线多头排列
            ma5 = np.mean(close[-5:])
            ma10 = np.mean(close[-10:])
            bullish_align = 1 if (ma5 > ma10 > ma20 > ma60) else 0

            # 量比：近5日均量 vs 20日均量
            avg_vol_5 = np.mean(vol[-5:])
            avg_vol_20 = np.mean(vol[-20:])
            vol_ratio = avg_vol_5 / avg_vol_20 if avg_vol_20 > 0 else 1.0

            # 放量倍数：最近一天 vs 20日均量
            vol_break = vol[-1] / avg_vol_20 if avg_vol_20 > 0 else 1.0

            # 趋势强度：近60日站在60日均线上方的天数占比
            above_ma60_days = np.sum(close[-60:] > ma60) / min(60, len(close))

            # MACD 金叉检测
            ema12 = pd.Series(close).ewm(span=12, adjust=False).mean()
            ema26 = pd.Series(close).ewm(span=26, adjust=False).mean()
            dif = ema12 - ema26
            dea = dif.ewm(span=9, adjust=False).mean()
            macd_golden = 1 if (dif.iloc[-1] > dea.iloc[-1] and dif.iloc[-2] <= dea.iloc[-2]) else 0
            macd_above_zero = 1 if dif.iloc[-1] > 0 else 0

            results[stock] = {
                'current_price': current_price,
                'ma20_dev': round((current_price - ma20) / ma20 * 100, 2),
                'ma60_dev': round((current_price - ma60) / ma60 * 100, 2),
                'bullish_align': bullish_align,
                'vol_ratio': round(vol_ratio, 2),
                'vol_break': round(vol_break, 2),
                'above_ma60_ratio': round(above_ma60_days, 2),
                'macd_golden': macd_golden,
                'macd_above_zero': macd_above_zero,
            }
        except Exception:
            continue

    if not results:
        return pd.DataFrame()
    return pd.DataFrame.from_dict(results, orient='index')


# ======================== 评分系统 ========================

def score_real_quality(fundamentals, cashflow_df):
    """
    实质量价评分（满分 40 分）
      - 营收同比增速   0-10分  (>20%满分)
      - 净利润同比增速 0-10分  (>30%满分)
      - ROE水平        0-10分  (>20%满分)
      - 现金流质量     0-5分   (OCF/NP > 0.8满分)
      - 毛利率水平     0-5分   (>30%满分)
    """
    scores = pd.Series(0.0, index=fundamentals.index)
    df = fundamentals.fillna(0)

    # 营收同比（0-10分）
    scores += np.clip(df['inc_revenue_year_on_year'] / 2, 0, 10)

    # 净利润同比（0-10分）
    scores += np.clip(df['inc_net_profit_year_on_year'] / 3, 0, 10)

    # ROE（0-10分）
    scores += np.clip(df['roe'] / 2, 0, 10)

    # 现金流质量（0-5分）
    if cashflow_df is not None and not cashflow_df.empty:
        ocf_ratio = cashflow_df['ocf_to_np'].reindex(scores.index).fillna(0)
        scores += np.clip(ocf_ratio.values / 0.16, 0, 5)

    # 毛利率（0-5分）
    scores += np.clip(df['gross_profit_margin'] / 6, 0, 5)

    return np.clip(scores, 0, 40)


def score_scissors_gap(fundamentals, industry_map):
    """
    剪刀差策略评分（满分 25 分）
      - PEG合理性        0-10分  (PEG越低越好)
      - 行业内相对估值   0-10分  (PE低于行业中位数越多越好)
      - 市值与增速背离度 0-5分   (市值小+增速高)
    """
    scores = pd.Series(0.0, index=fundamentals.index)
    df = fundamentals.copy()

    # PEG评分（0-10分）：PEG < 0.5 得满分
    profit_growth = df['inc_net_profit_year_on_year'].fillna(0).clip(lower=1)
    pe = df['pe_ratio'].fillna(100).clip(lower=0.1)
    peg = pe / profit_growth
    scores += np.clip((1.5 - peg) * 6.67, 0, 10)

    # 行业内相对估值（0-10分）
    df = df.copy()
    df['industry'] = df.index.map(lambda x: industry_map.get(x, '未知'))
    for ind_name in df['industry'].unique():
        mask = df['industry'] == ind_name
        ind_pe = df.loc[mask, 'pe_ratio'].dropna()
        if len(ind_pe) < 3:
            continue
        pe_median = ind_pe.median()
        if pe_median <= 0:
            continue
        ind_idx = ind_pe.index
        pe_ratio_col = df.loc[ind_idx, 'pe_ratio']
        discount = 1 - pe_ratio_col / pe_median
        scores.loc[ind_idx] += np.clip(discount * 10, 0, 10)

    # 市值与增速背离（0-5分）：行业内增速排名 > 市值排名 → 加分
    df['cap_rank'] = df.groupby('industry')['market_cap'].rank(pct=True)
    df['growth_rank'] = df.groupby('industry')['inc_net_profit_year_on_year'].rank(pct=True)
    divergence = df['growth_rank'].fillna(0) - df['cap_rank'].fillna(0)
    scores += np.clip(divergence * 5, 0, 5)

    return np.clip(scores, 0, 25)


def score_price_rise(fundamentals, gross_margin_prev):
    """
    涨价线评分（满分 20 分）
      - 毛利率环比改善    0-8分
      - 营收加速增长      0-7分
      - 涨价驱动特征      0-5分
    """
    scores = pd.Series(0.0, index=fundamentals.index)
    df = fundamentals.fillna(0)

    # 毛利率环比改善（0-8分）
    if gross_margin_prev is not None and not gross_margin_prev.empty:
        gm_prev = gross_margin_prev['gross_margin_prev'].reindex(scores.index).fillna(0)
        gm_change = df['gross_profit_margin'].values - gm_prev.values
        scores += np.clip(gm_change * 2, 0, 8)

    # 营收加速增长（0-7分）：当前YoY增速本身越高越好
    scores += np.clip(df['inc_revenue_year_on_year'] / 7, 0, 7)

    # 涨价驱动特征（0-5分）
    mask = (df['gross_profit_margin'] > 20) & \
           (df['inc_revenue_year_on_year'] > 10) & \
           (df['pe_ratio'].fillna(999) < 40)
    scores[mask.values] += 5

    return np.clip(scores, 0, 20)


def score_technical(tech_df):
    """
    技术面评分（满分 15 分）
      - 均线多头排列      0-4分
      - 量价配合          0-4分
      - 趋势强度          0-4分
      - MACD信号          0-3分
    """
    if tech_df is None or tech_df.empty:
        return pd.Series(0.0)

    scores = pd.Series(0.0, index=tech_df.index)

    # 均线多头排列（0-4分）
    scores += tech_df['bullish_align'].fillna(0) * 4

    # 量价配合（0-4分）
    vol_price = ((tech_df['vol_break'].fillna(0) > 1.0) &
                 (tech_df['ma20_dev'].fillna(-999) > 0)).astype(float) * 2
    vol_price += np.clip(tech_df['vol_ratio'].fillna(0) - 0.5, 0, 1) * 2
    scores += np.clip(vol_price, 0, 4)

    # 趋势强度（0-4分）
    scores += tech_df['above_ma60_ratio'].fillna(0) * 4

    # MACD信号（0-3分）
    scores += tech_df['macd_golden'].fillna(0) * 2
    scores += tech_df['macd_above_zero'].fillna(0) * 1

    return np.clip(scores, 0, 15)


# ======================== 硬性过滤条件 ========================

def apply_hard_filters(fundamentals, tech_df=None, verbose=False):
    """
    硬性过滤：不满足基本条件的直接排除
    返回通过过滤的股票列表
    """
    cfg = SCREEN_CONFIG
    df = fundamentals.copy()

    mask = pd.Series(True, index=df.index)
    stats = {}  # 记录每个条件的通过数

    # 营收同比
    cond = df['inc_revenue_year_on_year'].fillna(-999) >= cfg['revenue_yoy_min']
    stats['营收YoY>={}%'.format(cfg['revenue_yoy_min'])] = cond.sum()
    mask &= cond

    # 净利润同比
    cond = df['inc_net_profit_year_on_year'].fillna(-999) >= cfg['profit_yoy_min']
    stats['净利YoY>={}%'.format(cfg['profit_yoy_min'])] = cond.sum()
    mask &= cond

    # ROE
    cond = df['roe'].fillna(0) >= cfg['roe_min']
    stats['ROE>={}%'.format(cfg['roe_min'])] = cond.sum()
    mask &= cond

    # 毛利率
    cond = df['gross_profit_margin'].fillna(0) >= cfg['gross_margin_min']
    stats['毛利率>={}%'.format(cfg['gross_margin_min'])] = cond.sum()
    mask &= cond

    # PE上限
    cond = (df['pe_ratio'].fillna(cfg['pe_ceiling'] + 1) <= cfg['pe_ceiling']) | df['pe_ratio'].isna()
    stats['PE<={}'.format(cfg['pe_ceiling'])] = cond.sum()
    mask &= cond

    # 市值下限
    cond = df['market_cap'].fillna(0) >= cfg['min_market_cap']
    stats['市值>={}亿'.format(cfg['min_market_cap'])] = cond.sum()
    mask &= cond

    # 技术面：量比
    if tech_df is not None and not tech_df.empty:
        common = mask.index.intersection(tech_df.index)
        vol_ok = tech_df.loc[common, 'vol_ratio'] >= cfg['vol_ratio_min']
        cond = pd.Series(True, index=mask.index)
        for idx in common:
            if idx in vol_ok.index and not vol_ok[idx]:
                cond[idx] = False
        stats['量比>={}'.format(cfg['vol_ratio_min'])] = cond.sum()
        mask &= cond

    stats['最终通过'] = mask.sum()

    if verbose:
        print('  [过滤诊断] 各条件通过数:')
        for k, v in stats.items():
            print('    {} : {} 只'.format(k, v))

    return df[mask].index.tolist()


# ======================== 主选股引擎 ========================

def run_screening(verbose=True):
    """
    主选股函数
    返回：综合评分排名 Top N 的股票 DataFrame
    """
    cfg = SCREEN_CONFIG

    # ── Step 1: 股票池 ──
    stock_universe = get_stock_universe()
    if verbose:
        print('[Step 1] 初始股票池: {} 只'.format(len(stock_universe)))

    # ── Step 2: 行业分类 ──
    industry_map = classify_industry(stock_universe)
    if verbose:
        print('[Step 2] 行业分类完成，覆盖 {} 个行业'.format(len(set(industry_map.values()))))

    # ── Step 3: 财务数据 ──
    stat_date = get_latest_report_date()
    prev_date = _prev_report_date(stat_date)
    if verbose:
        print('[Step 3] 财报期: {}  |  对照期: {}'.format(stat_date, prev_date))

    fundamentals = fetch_fundamentals(stock_universe, stat_date)
    if fundamentals.empty:
        print('[ERROR] 未获取到财务数据')
        return pd.DataFrame()

    fundamentals = fundamentals.dropna(subset=['inc_revenue_year_on_year', 'roe'])
    if verbose:
        print('        获取到 {} 只有效财务数据'.format(len(fundamentals)))

    # ── Step 4: 现金流质量 ──
    report_periods = _get_report_periods(stat_date, 4)
    cashflow_df = fetch_cashflow_quality(fundamentals.index.tolist(), report_periods)
    if verbose:
        cf_count = len(cashflow_df) if cashflow_df is not None else 0
        print('[Step 4] 现金流数据: {} 只'.format(cf_count))

    # ── Step 5: 上期毛利率 ──
    gross_margin_prev = fetch_gross_margin_prev(fundamentals.index.tolist(), prev_date)
    if verbose:
        gm_count = len(gross_margin_prev) if gross_margin_prev is not None else 0
        print('[Step 5] 上期毛利率: {} 只'.format(gm_count))

    # ── Step 6: 技术面数据 ──
    tech_df = fetch_technical(fundamentals.index.tolist(), days=80)
    if verbose:
        tech_count = len(tech_df) if tech_df is not None else 0
        print('[Step 6] 技术面数据: {} 只'.format(tech_count))

    # ── Step 7: 硬性过滤 ──
    passed_stocks = apply_hard_filters(fundamentals, tech_df, verbose=verbose)
    if verbose:
        print('[Step 7] 硬性过滤后: {} 只'.format(len(passed_stocks)))

    if len(passed_stocks) == 0:
        print('[WARNING] 无股票通过硬性过滤，可尝试放宽 SCREEN_CONFIG 参数')
        return pd.DataFrame()

    fundamentals = fundamentals.loc[fundamentals.index.isin(passed_stocks)]

    # ── Step 8: 四项评分 ──
    score_real = score_real_quality(fundamentals, cashflow_df)
    score_gap = score_scissors_gap(fundamentals, industry_map)
    score_rise = score_price_rise(fundamentals, gross_margin_prev)

    if tech_df is not None and not tech_df.empty:
        score_tech = score_technical(tech_df).reindex(fundamentals.index).fillna(0)
    else:
        score_tech = pd.Series(0.0, index=fundamentals.index)

    # ── Step 9: 综合评分 ──
    total_score = (score_real + score_gap + score_rise + score_tech).round(2)

    # ── Step 10: 构建结果表 ──
    result = fundamentals.copy()
    result['total_score'] = total_score
    result['score_real_quality'] = score_real.round(1)
    result['score_scissors_gap'] = score_gap.round(1)
    result['score_price_rise'] = score_rise.round(1)
    result['score_technical'] = score_tech.round(1)
    result['industry'] = result.index.map(lambda x: industry_map.get(x, '未知'))
    result['sector_tags'] = [','.join(tag_sector(idx, industry_map)) for idx in result.index]
    result['stock_name'] = [
        get_security_info(idx).display_name for idx in result.index
    ]

    # 合并技术面数据
    if tech_df is not None and not tech_df.empty:
        for col in ['current_price', 'ma20_dev', 'vol_break', 'macd_golden']:
            if col in tech_df.columns:
                result[col] = tech_df[col].reindex(result.index)

    # 排序 & Top N
    result = result.sort_values('total_score', ascending=False)
    result = result.head(cfg['top_n'])

    # 选列输出
    output_cols = [
        'stock_name', 'total_score',
        'score_real_quality', 'score_scissors_gap', 'score_price_rise', 'score_technical',
        'inc_revenue_year_on_year', 'inc_net_profit_year_on_year',
        'roe', 'gross_profit_margin', 'pe_ratio', 'market_cap',
        'industry', 'sector_tags',
    ]
    output_cols = [c for c in output_cols if c in result.columns]
    result = result[output_cols]

    if verbose:
        print('[Step 10] 最终输出 Top {} 只'.format(len(result)))
        print('=' * 80)

    return result


# ======================== 板块专项筛选 ========================

def screen_by_sector(result_df, sector_name):
    """从结果中按板块标签筛选"""
    if result_df.empty or 'sector_tags' not in result_df.columns:
        return result_df
    return result_df[result_df['sector_tags'].str.contains(sector_name, na=False)]


def print_sector_summary(result_df):
    """打印各板块分布汇总"""
    if result_df.empty:
        print('无筛选结果')
        return

    print('\n' + '=' * 60)
    print('板块分布')
    print('=' * 60)

    all_sectors = set()
    for tags in result_df['sector_tags']:
        for t in str(tags).split(','):
            t = t.strip()
            if t:
                all_sectors.add(t)

    for sector in sorted(all_sectors):
        sub = screen_by_sector(result_df, sector)
        if not sub.empty:
            top_name = sub.iloc[0]['stock_name']
            print('  {}: {} 只 | 均分: {:.1f} | 最高: {}({:.0f}分)'.format(
                sector, len(sub), sub['total_score'].mean(),
                top_name, sub.iloc[0]['total_score']
            ))


# ======================== 格式化输出 ========================

def print_results(result_df, top_n=20):
    """格式化打印选股结果"""
    if result_df.empty:
        print('[EMPTY] 无符合条件股票')
        return

    header = (
        '{:<4} {:<8} {:<6} {:<8} {:<8} {:<8} {:<8} '
        '{:<8} {:<8} {:<6} {:<6} {:<8} {}'
    ).format(
        '排名', '名称', '总分', '实质量价', '剪刀差', '涨价线', '技术面',
        '营收YoY', '净利YoY', 'ROE', 'PE', '市值(亿)', '标签'
    )

    print('\n' + '=' * 100)
    print('{:^80}'.format('实质量价 + 剪刀差 + 涨价线  选股结果'))
    print('=' * 100)
    print(header)
    print('-' * 100)

    for i, (idx, row) in enumerate(result_df.head(top_n).iterrows()):
        name = str(row.get('stock_name', idx[:6]))[:8]
        tags = str(row.get('sector_tags', ''))
        ind = str(row.get('industry', ''))[:4]
        label = '{}/{}'.format(ind, tags) if tags else ind

        print(
            '{:<4} {:<8} {:<6.1f} {:<8.1f} {:<8.1f} {:<8.1f} {:<8.1f} '
            '{:<8.1f} {:<8.1f} {:<6.1f} {:<6.1f} {:<8.1f} {}'.format(
                i + 1, name, row['total_score'],
                row['score_real_quality'], row['score_scissors_gap'],
                row['score_price_rise'], row['score_technical'],
                row['inc_revenue_year_on_year'], row['inc_net_profit_year_on_year'],
                row['roe'], row['pe_ratio'], row['market_cap'],
                label
            )
        )
    print('-' * 100)


# ======================== 策略入口（聚宽模拟交易）====================

def initialize(context):
    """聚宽策略初始化入口 —— 每月选股一次"""
    set_benchmark('000300.XSHG')
    set_option('use_real_price', True)
    log.info('=== 实质量价选股工具 初始化 ===')
    run_monthly(monthly_screening, monthday=1, time='09:30')


def monthly_screening(context):
    """月度选股更新"""
    log.info('>>> 月度选股 ' + str(context.current_dt.date()))
    result = run_screening(verbose=False)
    if result.empty:
        log.info('本月无符合条件的股票')
        return
    g.selected_stocks = result
    log.info('本月选出 {} 只股票'.format(len(result)))
    print_results(result, top_n=15)
    print_sector_summary(result)


# ======================== 独立运行入口 ========================

if __name__ == '__main__':
    print('开始运行选股筛选 ...')
    print('筛选时间: {}'.format(datetime.now().strftime('%Y-%m-%d %H:%M:%S')))
    print('财报期: {}'.format(get_latest_report_date()))

    results = run_screening(verbose=True)

    if not results.empty:
        print_results(results, top_n=30)
        print_sector_summary(results)

        # 分板块展示
        for sector in ['AI硬件链', '商业航天', '涨价线', '6G/政策驱动']:
            sub = screen_by_sector(results, sector)
            if not sub.empty:
                print('\n--- {} 板块 Top 10 ---'.format(sector))
                print_results(sub, top_n=10)
    else:
        print('未筛选出符合条件的股票，可尝试调整 SCREEN_CONFIG 中的参数')
