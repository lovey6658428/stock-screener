"""
选股工具 —— QV量化价值投资 + 实质量价 + 剪刀差 + 辨识度
数据源：AKShare（东方财富财报 + Sina K线）
界面：Streamlit

选股逻辑（融合《量化价值投资》Gray & Carlisle QV策略）：
  QV核心原则：先找便宜，再筛质量，不被价值陷阱骗
  一、安全边际：排除ST、无营收支撑、财务造假嫌疑（应计异常）
  二、估值筛选：综合PE + PB排名，寻找深度低估（类比EBIT/TEV）
  三、质量筛选：FQ-Score（简化Piotroski F-Score 6信号）过滤价值陷阱
  四、评分体系：价值(40) + 质量(30) + 辨识度(15) + 技术面(15)
  五、最终输出：高质量价值股 + 板块龙头 + 剪刀差套利标的
"""

import streamlit as st
import akshare as ak
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# ======================== 页面配置 ========================

st.set_page_config(
    page_title='实质量价选股',
    page_icon='📈',
    layout='wide',
    initial_sidebar_state='expanded',
)

# ======================== 默认阈值 ========================

DEFAULT_CONFIG = {
    # 业绩线硬过滤
    'revenue_yoy_min': 0,
    'profit_yoy_min': -10,
    'roe_min': 5.0,
    'gross_margin_min': 10.0,
    # 估值硬过滤
    'pe_ceiling': 60,
    # 输出
    'top_n': 50,
    'exclude_st': True,
    'tech_days': 80,
}

# ======================== 板块关键词（行业主题识别）=====================

SECTOR_KEYWORDS = {
    'AI硬件链': ['光模块', '光通信', '光纤', '光缆', '算力', '服务器', '数据中心',
                'CPO', '铜箔', '电子布', '磷化铟', '存储芯片', '算力租赁', '芯片',
                '半导体', '通信设备', 'IT服务', '计算机'],
    '商业航天': ['卫星', '航天', '火箭', '北斗', '导航', '海上发射', '太空',
                '商业航天', '低轨', '星载', '遥感', '军工'],
    '涨价线': ['存储芯片', '铜箔', '光纤', '电子布', '磷化铟', '氦气', '化工',
              '有色金属', '稀土', '材料', '硅', '锂', '钴', '镍'],
    '6G/政策驱动': ['6G', '太赫兹', '毫米波', '天线', '射频', '通信设备'],
}


def tag_sectors(name):
    tags = []
    for sector, keywords in SECTOR_KEYWORDS.items():
        if any(kw in name for kw in keywords):
            tags.append(sector)
    return tags if tags else ['其他']


# ======================== 代码转换 ========================

def to_sina_symbol(code):
    if code.startswith(('0', '3', '2')):
        return 'sz' + code
    elif code.startswith(('6', '8', '4', '9')):
        return 'sh' + code
    return 'sz' + code


# ======================== 数据获取（带缓存）=======================

@st.cache_data(ttl=3600)
def fetch_stock_list():
    df = ak.stock_info_a_code_name()
    df.columns = ['code', 'name']
    df['code'] = df['code'].astype(str).str.zfill(6)
    return df


@st.cache_data(ttl=3600)
def fetch_quarterly_financials(report_date):
    """
    季度财报 — stock_yjbb_em 实际列名映射
    """
    try:
        df = ak.stock_yjbb_em(date=report_date)
    except Exception:
        return pd.DataFrame()

    if df.empty:
        return df

    col_map = {
        '股票代码': 'code',
        '股票简称': 'name',
        '营业总收入-营业总收入': 'total_revenue',
        '营业总收入-同比增长': 'revenue_yoy',
        '净利润-净利润': 'net_profit',
        '净利润-同比增长': 'profit_yoy',
        '每股收益': 'eps',
        '每股净资产': 'bps',
        '净资产收益率': 'roe',
        '销售毛利率': 'gross_margin',
        '每股经营现金流量': 'ocf_per_share',
        '所处行业': 'industry',
    }
    rename = {k: v for k, v in col_map.items() if k in df.columns}
    df = df.rename(columns=rename)
    df['code'] = df['code'].astype(str).str.zfill(6)

    for col in ['total_revenue', 'revenue_yoy', 'profit_yoy', 'roe', 'gross_margin',
                'net_profit', 'eps', 'bps', 'ocf_per_share']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df


@st.cache_data(ttl=300)
def fetch_daily_sina(sina_symbol, days=80):
    """Sina 日K线"""
    start_date = (datetime.now() - timedelta(days=days + 30)).strftime('%Y%m%d')
    end_date = datetime.now().strftime('%Y%m%d')
    try:
        df = ak.stock_zh_a_daily(
            symbol=sina_symbol, start_date=start_date,
            end_date=end_date, adjust='qfq'
        )
        return df
    except Exception:
        return pd.DataFrame()


# ======================== 技术指标 ========================

def compute_technical(df_hist):
    if df_hist.empty or len(df_hist) < 60:
        return None

    close = df_hist['close'].values
    vol = df_hist['volume'].values

    if len(close) < 60:
        return None

    current_price = float(close[-1])
    ma5 = np.mean(close[-5:])
    ma10 = np.mean(close[-10:])
    ma20 = np.mean(close[-20:])
    ma60 = np.mean(close[-min(60, len(close)):])

    bullish_align = 1 if (ma5 > ma10 > ma20 > ma60) else 0

    avg_vol_5 = np.mean(vol[-5:])
    avg_vol_20 = np.mean(vol[-20:])
    vol_ratio = avg_vol_5 / avg_vol_20 if avg_vol_20 > 0 else 1.0
    vol_break = vol[-1] / avg_vol_20 if avg_vol_20 > 0 else 1.0

    above_ma60 = np.sum(close[-60:] > ma60) / min(60, len(close))

    ema12 = pd.Series(close).ewm(span=12, adjust=False).mean()
    ema26 = pd.Series(close).ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    macd_golden = 1 if (dif.iloc[-1] > dea.iloc[-1] and dif.iloc[-2] <= dea.iloc[-2]) else 0
    macd_above_zero = 1 if dif.iloc[-1] > 0 else 0

    return {
        'price': current_price,
        'ma20_dev': round((current_price - ma20) / ma20 * 100, 2),
        'ma60_dev': round((current_price - ma60) / ma60 * 100, 2),
        'bullish_align': bullish_align,
        'vol_ratio': round(vol_ratio, 2),
        'vol_break': round(vol_break, 2),
        'above_ma60_ratio': round(above_ma60, 2),
        'macd_golden': macd_golden,
        'macd_above_zero': macd_above_zero,
    }


# ======================== FQ-Score（简化 Piotroski F-Score，6信号）=====================

def calc_fq_score(row):
    """
    Financial Quality Score (0-6)
    基于《量化价值投资》改进的FS分值理念，用可获取数据实现的6信号版

    当前质量 (3信号):
      Q1: ROE > 0           — 公司盈利
      Q2: OCF/Share > 0     — 经营现金流为正
      Q3: OCF/Share > EPS   — 现金流 > 会计利润（低应计=高质量，防造假）

    增长信号 (2信号):
      Q4: 营收YoY > 0       — 营收在增长
      Q5: 净利YoY > 0       — 利润在增长

    改善信号 (1信号):
      Q6: 毛利率环比提升    — 竞争力在增强
    """
    score = 0
    roe = float(row.get('roe', 0) or 0)
    ocf = float(row.get('ocf_per_share', 0) or 0)
    eps = float(row.get('eps', 0) or 0)
    rev_yoy = float(row.get('revenue_yoy', 0) or 0)
    prof_yoy = float(row.get('profit_yoy', 0) or 0)
    gm_curr = float(row.get('gross_margin', 0) or 0)
    gm_prev = float(row.get('gross_margin_prev', 0) or 0)

    # 当前质量
    if roe > 0:
        score += 1
    if ocf > 0:
        score += 1
    if ocf > eps and eps > 0:
        score += 1

    # 增长信号
    if rev_yoy > 0:
        score += 1
    if prof_yoy > 0:
        score += 1

    # 改善信号
    if gm_prev > 0 and gm_curr > gm_prev:
        score += 1

    return score


# ======================== 评分系统 ========================

def score_value(df_passed):
    """
    估值评分（满分 40）—— QV核心：先找便宜
      综合PE排名       0-20分  (PE越低越好)
      综合PB排名       0-15分  (PB越低越好)
      价值-成长匹配    0-5分   (低PE+高增长=PEG优势)
    """
    scores = pd.Series(15.0, index=df_passed.index)

    # PE排名分（0-20）
    pe = df_passed['pe'].copy()
    pe_valid = pe.dropna()
    if len(pe_valid) > 10:
        pe_rank = pe.rank(ascending=True, pct=True)  # PE低→排名靠前
        scores += (1 - pe_rank).fillna(0.5) * 20

    # PB排名分（0-15），PB = price / bps
    if 'bps' in df_passed.columns and 'price' in df_passed.columns:
        pb = np.where(
            df_passed['bps'].abs() > 0.01,
            df_passed['price'] / df_passed['bps'].abs(),
            np.nan
        )
        pb_series = pd.Series(pb, index=df_passed.index).replace([np.inf, -np.inf], np.nan)
        pb_valid = pb_series.dropna()
        if len(pb_valid) > 10:
            pb_rank = pb_series.rank(ascending=True, pct=True)
            scores += (1 - pb_rank).fillna(0.5) * 15

    # PEG优势（0-5分）
    profit_growth = df_passed['profit_yoy'].fillna(0).clip(lower=1)
    pe_series = df_passed['pe'].fillna(50).clip(lower=0.1)
    peg = pe_series / profit_growth
    scores += np.clip((1.5 - peg) * 3.33, 0, 5)

    return np.clip(scores, 0, 40)


def score_quality(df_passed):
    """
    质量评分（满分 30）—— QV核心：再筛质量，避免价值陷阱
      FQ-Score基础分    0-18分  (6信号×3分)
      盈利能力          0-6分   (ROE水平)
      现金流质量        0-6分   (经营现金流/收益比)
    """
    scores = pd.Series(0.0, index=df_passed.index)

    # FQ-Score（0-18分）
    fq = df_passed['fq_score'].fillna(0)
    scores += fq * 3

    # ROE水平（0-6分）
    roe = df_passed['roe'].fillna(0).clip(lower=0)
    scores += np.clip(roe / 4, 0, 6)

    # 现金流质量（0-6分）
    ocf = df_passed['ocf_per_share'].fillna(0)
    eps = df_passed['eps'].fillna(0)
    ocf_quality = np.where(eps > 0, (ocf / eps).clip(0, 2), 0)
    scores += pd.Series(ocf_quality, index=df_passed.index).fillna(0) * 3

    return np.clip(scores, 0, 30)


def score_recognition(row):
    """
    辨识度评分（满分 15）
      营收规模(行业排名)    0-5分
      利润规模(行业排名)    0-5分
      业绩确定性            0-5分
    """


def score_recognition(row):
    """
    辨识度评分（满分 15）
      营收规模(行业排名)    0-5分  (营收越大辨识度越高)
      利润规模(行业排名)    0-5分  (利润越高辨识度越高)
      业绩确定性            0-5分  (营收+利润双高，确定性最强)
    """
    s = 0.0
    rev_rank = float(row.get('rev_rank_pct', 0.5) or 0.5)
    prof_rank = float(row.get('profit_rank_pct', 0.5) or 0.5)

    s += np.clip(rev_rank * 5, 0, 5)
    s += np.clip(prof_rank * 5, 0, 5)

    # 业绩确定性：营收增速 > 20% 且 净利增速 > 30%
    rev_yoy = float(row.get('revenue_yoy', 0) or 0)
    prof_yoy = float(row.get('profit_yoy', 0) or 0)
    if rev_yoy > 20 and prof_yoy > 30:
        s += 5
    elif rev_yoy > 10 and prof_yoy > 15:
        s += 3
    elif rev_yoy > 0 and prof_yoy > 0:
        s += 1

    return min(s, 15)


def score_technical(tech):
    """
    技术面评分（满分 15）
      均线多头排列    0-4分
      量价配合        0-4分
      趋势强度        0-4分
      MACD信号        0-3分
    """
    if tech is None:
        return 5.0
    s = 0.0
    s += tech.get('bullish_align', 0) * 4
    vol_price = (1 if tech.get('vol_break', 0) > 1.0 and tech.get('ma20_dev', -999) > 0 else 0) * 2
    vol_price += np.clip(tech.get('vol_ratio', 0) - 0.5, 0, 1) * 2
    s += min(vol_price, 4)
    s += tech.get('above_ma60_ratio', 0) * 4
    s += tech.get('macd_golden', 0) * 2
    s += tech.get('macd_above_zero', 0) * 1
    return min(s, 15)


# ======================== 报告期 ========================

def get_report_dates():
    today = datetime.now()
    y, m = today.year, today.month
    if m <= 4:
        return '%d0331' % (y - 1), '%d1231' % (y - 1)
    elif m <= 8:
        return '%d0331' % y, '%d1231' % (y - 1)
    elif m <= 10:
        return '%d0630' % y, '%d0331' % y
    else:
        return '%d0930' % y, '%d0630' % y


def fmt_report_date(d):
    return '{}-{}'.format(d[:4], {3: 'Q1', 6: 'Q2', 9: 'Q3', 12: 'Q4'}.get(int(d[4:6]), 'Q?'))


# ======================== 主流程 ========================

def run_full_screening(config, progress_bar, status_text):
    # ── Step 1: 股票池 ──
    status_text.text('获取股票列表 ...')
    stocks = fetch_stock_list()

    # 避雷：排除ST、退市股
    if config.get('exclude_st', True):
        stocks = stocks[~stocks['name'].str.contains(r'ST|退市|\*ST', na=False)]
    stocks = stocks[~stocks['code'].str.startswith(('87', '88', '83', '84'))]
    progress_bar.progress(5)

    # ── Step 2: 财报 ──
    current_report, prev_report = get_report_dates()
    curr_label = fmt_report_date(current_report)
    prev_label = fmt_report_date(prev_report)

    status_text.text('获取 {} 财报 ...'.format(curr_label))
    df_curr = fetch_quarterly_financials(current_report)
    progress_bar.progress(15)

    if df_curr.empty:
        return pd.DataFrame(), {'error': '财报数据为空，检查网络'}

    status_text.text('获取 {} 财报（毛利率环比）...'.format(prev_label))
    df_prev = fetch_quarterly_financials(prev_report)
    progress_bar.progress(25)

    if not df_prev.empty and 'gross_margin' in df_prev.columns:
        gm_prev_map = df_prev.set_index('code')['gross_margin'].to_dict()
    else:
        gm_prev_map = {}

    # ── Step 3: 基本面硬过滤 + 避雷 ──
    status_text.text('基本面过滤 + 避雷 ...')
    df = df_curr.copy()
    df['gross_margin_prev'] = df['code'].map(gm_prev_map)
    df['sector_tags'] = df['name'].apply(tag_sectors).apply(lambda x: ','.join(x))

    # 避雷：排除无营收的纯情绪标的（营收为空或为0）
    mask_anti_fraud = df['total_revenue'].fillna(0) > 1e4  # 营收 > 1万
    n_fraud = int((~mask_anti_fraud).sum())

    diagnostics = {}
    diagnostics['排除无营收'] = int(n_fraud)

    # 业绩硬过滤
    masks = {}
    masks['营收YoY'] = df['revenue_yoy'].fillna(-999) >= config['revenue_yoy_min']
    masks['净利YoY'] = df['profit_yoy'].fillna(-999) >= config['profit_yoy_min']
    masks['ROE'] = df['roe'].fillna(-999) >= config['roe_min']
    masks['毛利率'] = df['gross_margin'].fillna(-999) >= config['gross_margin_min']

    for label, m in masks.items():
        diagnostics[label] = int(m.sum())

    mask_all = mask_anti_fraud
    for m in masks.values():
        mask_all &= m

    diagnostics['基本面过'] = int(mask_all.sum())
    df_passed = df[mask_all].copy()

    if df_passed.empty:
        diagnostics['error'] = '无股票通过基本面过滤，请放宽参数'
        return pd.DataFrame(), diagnostics

    # ── Step 4: 行业内排名计算（辨识度 + 剪刀差依赖）──
    if 'industry' in df_passed.columns and 'total_revenue' in df_passed.columns:
        # 营收规模排名（行业内，排名越高越大）
        df_passed['rev_rank_pct'] = df_passed.groupby('industry')['total_revenue'].rank(pct=True)
    else:
        df_passed['rev_rank_pct'] = 0.5

    if 'industry' in df_passed.columns and 'net_profit' in df_passed.columns:
        df_passed['profit_rank_pct'] = df_passed.groupby('industry')['net_profit'].rank(pct=True)
    else:
        df_passed['profit_rank_pct'] = 0.5

    # ── Step 4.5: 计算FQ-Score质量分 ──
    df_passed['fq_score'] = df_passed.apply(calc_fq_score, axis=1)

    # 质量硬过滤：FQ-Score >= 2，排除基本面极差的「价值陷阱」
    mask_quality = df_passed['fq_score'] >= 2
    diagnostics['FQ≥2(防陷阱)'] = int(mask_quality.sum())
    df_passed = df_passed[mask_quality].copy()
    diagnostics['基本面过'] = len(df_passed)

    if df_passed.empty:
        diagnostics['error'] = '无股票通过质量过滤(FQ-Score≥2)，请放宽业绩参数'
        return pd.DataFrame(), diagnostics

    progress_bar.progress(35)

    # ── Step 5: K线 + 技术指标（仅过滤后）──
    n_passed = len(df_passed)
    status_text.text('获取K线 & 技术指标 ({} 只) ...'.format(n_passed))

    tech_results = {}
    for i, (_, row) in enumerate(df_passed.iterrows()):
        code = row['code']
        sina_sym = to_sina_symbol(code)
        df_hist = fetch_daily_sina(sina_sym, days=config.get('tech_days', 80))
        tech = compute_technical(df_hist)
        if tech is not None:
            tech_results[code] = tech

        if (i + 1) % 30 == 0:
            progress_bar.progress(35 + int(45 * (i + 1) / n_passed))
            status_text.text('K线: {}/{}'.format(i + 1, n_passed))

    progress_bar.progress(80)

    # ── Step 6: 计算估值 ──
    status_text.text('计算估值 & PE ...')

    df_passed['price'] = df_passed['code'].map(lambda c: tech_results.get(c, {}).get('price'))
    df_passed['pe'] = np.where(
        (df_passed['eps'].abs() > 0.001) & df_passed['price'].notna(),
        df_passed['price'] / (df_passed['eps'].abs() * 4),
        np.nan
    )
    df_passed.loc[df_passed['net_profit'] < 0, 'pe'] = np.nan

    # 市值估算（亿元）
    df_passed['market_cap'] = np.where(
        df_passed['eps'].abs() > 0.001,
        df_passed['price'] * (df_passed['net_profit'].abs() / df_passed['eps'].abs()) / 1e8,
        np.nan
    )

    # PB = price / bps
    df_passed['pb'] = np.where(
        df_passed['bps'].abs() > 0.01,
        df_passed['price'] / df_passed['bps'].abs(),
        np.nan
    )

    # 行业内市值排名
    if 'industry' in df_passed.columns:
        df_passed['cap_rank_pct'] = df_passed.groupby('industry')['market_cap'].rank(pct=True)
    else:
        df_passed['cap_rank_pct'] = 0.5

    # 增速排名
    if 'industry' in df_passed.columns:
        df_passed['growth_rank_pct'] = df_passed.groupby('industry')['profit_yoy'].rank(pct=True)
    else:
        df_passed['growth_rank_pct'] = 0.5

    # PE 过滤（有数据才过滤，无数据放行）
    has_pe = df_passed['pe'].notna()
    mask_pe = has_pe & (df_passed['pe'] <= config['pe_ceiling'])
    diagnostics['PE'] = int(mask_pe.sum())

    mask_all2 = mask_pe | ~has_pe
    diagnostics['最终通过'] = int(mask_all2.sum())

    df_passed = df_passed[mask_all2].copy()

    if df_passed.empty:
        diagnostics['error'] = '无股票通过PE过滤，请放宽PE上限'
        return pd.DataFrame(), diagnostics

    progress_bar.progress(88)

    # ── Step 7: QV综合评分 ──
    status_text.text('计算 QV 综合评分 ...')

    s_value = score_value(df_passed)
    s_quality = score_quality(df_passed)
    s_tech_all = df_passed['code'].apply(
        lambda c: score_technical(tech_results.get(c))
    )

    # 辨识度逐行计算
    s_recog = pd.Series([
        score_recognition(row) for _, row in df_passed.iterrows()
    ], index=df_passed.index)

    total_score = (s_value + s_quality + s_recog + s_tech_all).round(1)

    df_passed['total'] = total_score
    df_passed['value_score'] = s_value.round(1)
    df_passed['quality_score'] = s_quality.round(1)
    df_passed['recognition'] = s_recog.round(1)
    df_passed['technical'] = s_tech_all.round(1)

    # 给股票打标签
    df_passed['qv_label'] = '价值股'
    mask_quality_high = df_passed['fq_score'] >= 5
    mask_value_high = df_passed['pe'].notna() & (df_passed['pe'] < df_passed['pe'].median())
    df_passed.loc[mask_quality_high & mask_value_high, 'qv_label'] = '⭐ 高质量价值'
    df_passed.loc[df_passed['fq_score'] >= 6, 'qv_label'] = '🏆 顶级质量'
    df_passed.loc[df_passed['fq_score'] <= 2, 'qv_label'] = '⚠️ 观察'

    # 合并技术指标
    for key in ['price', 'vol_ratio', 'vol_break', 'ma20_dev',
                'bullish_align', 'macd_golden']:
        df_passed[key] = df_passed['code'].map(lambda c: tech_results.get(c, {}).get(key))

    # 毛利率环比
    df_passed['gm_change'] = df_passed['gross_margin'] - df_passed['gross_margin_prev'].fillna(0)

    df_passed = df_passed.sort_values('total', ascending=False)
    df_passed = df_passed.head(config['top_n'])
    df_passed.insert(0, 'rank', range(1, len(df_passed) + 1))

    progress_bar.progress(100)
    status_text.text('完成！{} 只入选'.format(len(df_passed)))

    return df_passed, diagnostics


# ======================== 个股详情分析 ========================

def show_stock_detail(row):
    """展示单只股票的完整投资价值分析"""

    code = row['code']
    name = row['name']
    fq = int(row.get('fq_score', 0))
    qv_label = row.get('qv_label', '')
    total_score = row.get('total', 0)

    # ── 基本信息卡片 ──
    st.markdown('---')
    st.markdown('### 📋 {} ({})  —  {}'.format(name, code, qv_label))

    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric('最新价', '{:.2f}'.format(row.get('price', 0) or 0))
    col_b.metric('PE', '{:.1f}'.format(row.get('pe', 0) or 0))
    col_c.metric('PB', '{:.1f}'.format(row.get('pb', 0) or 0))
    col_d.metric('市值(亿)', '{:.1f}'.format(row.get('market_cap', 0) or 0))

    col_a2, col_b2, col_c2, col_d2 = st.columns(4)
    col_a2.metric('行业', str(row.get('industry', '未知')))
    col_b2.metric('板块标签', str(row.get('sector_tags', '其他')))
    col_c2.metric('综合评分', '{:.1f}/100'.format(total_score))
    col_d2.metric('FQ-Score', '{}/6'.format(fq))

    st.markdown('---')

    # ── 评分拆解 ──
    st.markdown('#### 📊 评分拆解')
    s_cols = st.columns(4)
    s_cols[0].metric('估值', '{:.1f}/40'.format(row.get('value_score', 0)), delta=None)
    s_cols[1].metric('质量', '{:.1f}/30'.format(row.get('quality_score', 0)), delta=None)
    s_cols[2].metric('辨识度', '{:.1f}/15'.format(row.get('recognition', 0)), delta=None)
    s_cols[3].metric('技术面', '{:.1f}/15'.format(row.get('technical', 0)), delta=None)

    # ── FQ-Score 6信号逐项拆解 ──
    st.markdown('#### 🔬 FQ-Score 逐项诊断 (Piotroski 简化版)')

    roe = float(row.get('roe', 0) or 0)
    ocf = float(row.get('ocf_per_share', 0) or 0)
    eps = float(row.get('eps', 0) or 0)
    rev_yoy = float(row.get('revenue_yoy', 0) or 0)
    prof_yoy = float(row.get('profit_yoy', 0) or 0)
    gm_curr = float(row.get('gross_margin', 0) or 0)
    gm_prev = float(row.get('gross_margin_prev', 0) or 0)

    signals = [
        ('Q1 盈利能力', 'ROE = {:.1f}%'.format(roe), roe > 0,
         '公司是否在赚钱'),
        ('Q2 现金生成', '经营现金流/股 = {:.2f}'.format(ocf), ocf > 0,
         '经营活动是否产生正向现金流'),
        ('Q3 应计质量', 'OCF/股({:.2f}) vs EPS({:.2f})'.format(ocf, eps), ocf > eps and eps > 0,
         '现金流是否 > 会计利润（低应计=高质量，防造假）'),
        ('Q4 营收增长', '营收YoY = {:.1f}%'.format(rev_yoy), rev_yoy > 0,
         '营业收入是否在增长'),
        ('Q5 利润增长', '净利YoY = {:.1f}%'.format(prof_yoy), prof_yoy > 0,
         '净利润是否在增长'),
        ('Q6 毛利改善', '毛利率 {:.1f}% → {:.1f}%'.format(gm_prev, gm_curr), gm_curr > gm_prev and gm_prev > 0,
         '毛利率环比是否提升（竞争力增强）'),
    ]

    for name, detail, passed, desc in signals:
        icon = '✅' if passed else '❌'
        if passed:
            st.success('{} {} **{}**  — {}'.format(icon, name, detail, desc))
        else:
            st.error('{} {} **{}**  — {}'.format(icon, name, detail, desc))

    # ── 实质量价线判断 ──
    st.markdown('---')
    st.markdown('#### 🎯 实质量价线 综合判断')

    # 实质量价线 = 业绩实 + 量价配合
    quality_pass = fq >= 4
    revenue_real = rev_yoy > 5 and float(row.get('total_revenue', 0) or 0) > 1e8
    profit_real = prof_yoy > 0 and float(row.get('net_profit', 0) or 0) > 0
    volume_price_ok = float(row.get('vol_ratio', 0) or 0) > 0.8
    price_trend_ok = float(row.get('ma20_dev', -999) or -999) > -5
    valuation_ok = (row.get('pe', 999) or 999) < 60

    conditions = [
        ('业绩质量过关 (FQ≥4)', quality_pass),
        ('真实营收支撑 (YoY>5% 且 营收>1亿)', revenue_real),
        ('盈利能力确认 (净利YoY>0 且 盈利为正)', profit_real),
        ('量价配合 (量比>0.8)', volume_price_ok),
        ('价格趋势 (站上MA20或偏离>-5%)', price_trend_ok),
        ('估值合理 (PE<60)', valuation_ok),
    ]

    passed_count = sum(1 for _, p in conditions if p)

    for cond_name, cond_pass in conditions:
        if cond_pass:
            st.success('✅ ' + cond_name)
        else:
            st.error('❌ ' + cond_name)

    st.markdown('---')

    # ── 最终结论 ──
    if passed_count >= 5:
        st.success('### 🏆 通过实质量价线 ({}/6)'.format(passed_count))
        st.markdown('> 该股票基本面扎实、业绩真实落地、量价配合良好，符合实质量价线的核心选股标准。')
        st.markdown('> **投资建议**：适合作为中长线配置标的，可结合板块轮动节奏分批建仓。')
    elif passed_count >= 4:
        st.warning('### ⚠️ 基本满足实质量价线 ({}/6)'.format(passed_count))
        st.markdown('> 大部分条件达标，但存在个别短板。建议关注未达标项的变化趋势，择机介入。')
    elif passed_count >= 3:
        st.warning('### ⚠️ 部分满足实质量价线 ({}/6)'.format(passed_count))
        st.markdown('> 存在明显短板，需等待基本面或技术面改善。可放入观察池，暂不建议重仓。')
    else:
        st.error('### ❌ 不满足实质量价线 ({}/6)'.format(passed_count))
        st.markdown('> 多项核心条件不达标，属于需要规避的标的。建议等待基本面实质性改善后再关注。')

    # ── 关键风险提示 ──
    st.markdown('#### ⚡ 风险提示')
    risks = []
    if fq <= 2:
        risks.append('FQ-Score仅{}/6，基本面质量偏低，存在价值陷阱风险'.format(fq))
    if ocf <= 0:
        risks.append('经营现金流为负，利润质量存疑')
    if ocf < eps and eps > 0:
        risks.append('经营现金流低于EPS，应计项目偏高，需关注利润真实性')
    if rev_yoy < -10:
        risks.append('营收同比大幅下滑{:.1f}%，业务萎缩风险'.format(rev_yoy))
    if prof_yoy < -20:
        risks.append('净利同比大幅下滑{:.1f}%，盈利能力恶化'.format(prof_yoy))
    if float(row.get('pe', 0) or 0) > 80:
        risks.append('PE高达{:.1f}，估值偏贵，安全边际不足'.format(row.get('pe', 0) or 0))

    if risks:
        for r in risks:
            st.warning('⚠️ ' + r)
    else:
        st.info('✅ 未发现明显风险信号')

    st.markdown('---')


# ======================== Streamlit UI ========================

def main():
    st.title('实质量价 · 选股')
    st.caption('回归基本面价值投资  |  业绩线 + 剪刀差 + 辨识度 + 避雷')

    with st.sidebar:
        st.header('筛选参数')

        current_report, prev_report = get_report_dates()
        st.info('财报期: {}  |  对比期: {}'.format(
            fmt_report_date(current_report), fmt_report_date(prev_report)))

        st.subheader('业绩线（硬过滤）')
        revenue_yoy_min = st.slider('营收同比 ≥ (%)', -50, 100, DEFAULT_CONFIG['revenue_yoy_min'], 5)
        profit_yoy_min = st.slider('净利同比 ≥ (%)', -50, 100, DEFAULT_CONFIG['profit_yoy_min'], 5)
        roe_min = st.slider('ROE ≥ (%)', -10.0, 40.0, DEFAULT_CONFIG['roe_min'], 1.0)
        gross_margin_min = st.slider('毛利率 ≥ (%)', 0.0, 80.0, DEFAULT_CONFIG['gross_margin_min'], 5.0)

        st.subheader('估值')
        pe_ceiling = st.slider('PE ≤', 0, 200, DEFAULT_CONFIG['pe_ceiling'], 5)

        st.subheader('输出')
        top_n = st.slider('最大输出', 10, 200, DEFAULT_CONFIG['top_n'], 10)
        exclude_st = st.checkbox('排除ST (避雷)', DEFAULT_CONFIG['exclude_st'])

        st.divider()
        run_btn = st.button('开始选股', type='primary', use_container_width=True)

    # ── 状态 ──
    if 'results' not in st.session_state:
        st.session_state.results = None
        st.session_state.diagnostics = None

    if run_btn:
        config = {
            'revenue_yoy_min': revenue_yoy_min,
            'profit_yoy_min': profit_yoy_min,
            'roe_min': roe_min,
            'gross_margin_min': gross_margin_min,
            'pe_ceiling': pe_ceiling,
            'top_n': top_n,
            'exclude_st': exclude_st,
            'tech_days': 80,
        }

        progress_bar = st.progress(0, '准备中...')
        status_text = st.empty()

        with st.spinner(''):
            results, diagnostics = run_full_screening(config, progress_bar, status_text)
            st.session_state.results = results
            st.session_state.diagnostics = diagnostics

    # ── 诊断 ──
    if st.session_state.diagnostics:
        with st.expander('过滤诊断', expanded=False):
            diag = st.session_state.diagnostics
            if 'error' in diag:
                st.error(diag['error'])
            else:
                cols = st.columns(len(diag))
                for i, (k, v) in enumerate(diag.items()):
                    cols[i].metric(k, '{:,}'.format(v))

    # ── 结果 ──
    if st.session_state.results is not None and not st.session_state.results.empty:
        df = st.session_state.results

        st.divider()
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric('入选', len(df))
        c2.metric('均分', '{:.1f}'.format(df['total'].mean()))
        c3.metric('最高', '{:.1f}'.format(df['total'].max()))
        c4.metric('板块数', df['sector_tags'].nunique())
        pe_val = df['pe'].dropna()
        c5.metric('PE中值', '{:.1f}'.format(pe_val.median()) if len(pe_val) > 0 else 'N/A')
        top_quality = (df['fq_score'] >= 5).sum()
        c6.metric('高质量(FQ≥5)', top_quality)

        all_sectors = sorted(set(
            t for tags in df['sector_tags'].dropna() for t in str(tags).split(',') if t
        ))
        selected_sectors = st.multiselect(
            '板块筛选', all_sectors, default=[], placeholder='全部板块', label_visibility='collapsed'
        )

        df_display = df.copy()
        if selected_sectors:
            df_display = df_display[df_display['sector_tags'].apply(
                lambda x: any(s in str(x) for s in selected_sectors)
            )]

        st.divider()

        display_cols = {
            'rank': '排名', 'code': '代码', 'name': '名称',
            'qv_label': 'QV标签', 'total': '总分',
            'value_score': '估值', 'quality_score': '质量',
            'recognition': '辨识度', 'technical': '技术面',
            'fq_score': 'FQ', 'revenue_yoy': '营收YoY%', 'profit_yoy': '净利YoY%',
            'roe': 'ROE%', 'gross_margin': '毛利率%', 'gm_change': '毛利Δ',
            'pe': 'PE', 'pb': 'PB', 'market_cap': '市值(亿)', 'price': '最新价',
            'vol_ratio': '量比', 'sector_tags': '板块',
        }
        cols_avail = [k for k in display_cols if k in df_display.columns]
        df_show = df_display[cols_avail].rename(
            columns={k: v for k, v in display_cols.items() if k in cols_avail}
        )

        fmt = {k: '{:.1f}' for k in ['总分', '估值', '质量', '辨识度', '技术面',
                                       '营收YoY%', '净利YoY%', 'ROE%', '毛利率%',
                                       '毛利Δ', 'PE', 'PB', '市值(亿)']}
        fmt.update({'最新价': '{:.2f}', '量比': '{:.2f}', 'FQ': '{:.0f}'})
        fmt = {k: v for k, v in fmt.items() if k in df_show.columns}

        st.dataframe(
            df_show.style.format(fmt).background_gradient(
                subset=['总分'], cmap='RdYlGn', vmin=30, vmax=80
            ),
            use_container_width=True, height=650, hide_index=True,
        )

        csv = df_show.to_csv(index=False).encode('utf-8-sig')
        st.download_button(
            '下载 CSV', csv,
            'stock_screen_{}.csv'.format(datetime.now().strftime('%Y%m%d')),
            'text/csv',
        )

        # ── 个股详情 ──
        st.divider()
        st.subheader('🔍 个股投资价值详情')

        stock_options = ['-- 点击选择股票 --'] + [
            '{}  {}  [{}]'.format(r['code'], r['name'], r['qv_label'])
            for _, r in df.iterrows()
        ]
        selected = st.selectbox('点击名称查看详情', stock_options, label_visibility='collapsed')

        if selected and not selected.startswith('--'):
            selected_code = selected.split()[0]
            stock_row = df[df['code'] == selected_code].iloc[0]
            show_stock_detail(stock_row)

        # 板块详情 + 龙头识别
        with st.expander('板块龙头 & 高质量价值股'):
            for sector in all_sectors:
                sub = df[df['sector_tags'].str.contains(sector, na=False)]
                if sub.empty:
                    continue

                # 龙头：辨识度最高的前3
                leaders = sub.nlargest(3, 'recognition')
                # 高质量价值：QV标签含星标的
                quality_value = sub[sub['qv_label'].str.contains('⭐|🏆', na=False)]
                # 低估套利：估值分最高的前3
                bargain = sub.nlargest(3, 'value_score')

                st.markdown('**{}** ({}只)'.format(sector, len(sub)))
                col_a, col_b = st.columns(2)
                with col_a:
                    st.caption('🏆 龙头（辨识度最高）')
                    for _, r in leaders.iterrows():
                        st.text('  {} {} | 辨识度:{:.0f} FQ:{:.0f}'.format(
                            r['code'], r['name'], r.get('recognition', 0), r.get('fq_score', 0)))
                with col_b:
                    st.caption('💰 低估标的（估值优势最大）')
                    for _, r in bargain.iterrows():
                        st.text('  {} {} | 估值:{:.0f} PE:{:.1f} PB:{:.1f}'.format(
                            r['code'], r['name'], r.get('value_score', 0),
                            r.get('pe', 0) or 0, r.get('pb', 0) or 0))

                if not quality_value.empty:
                    with st.expander('⭐ 高质量价值股 ({}只)'.format(len(quality_value))):
                        for _, r in quality_value.iterrows():
                            st.text('  {} {} | FQ:{:.0f} 总:{:.0f} PE:{:.1f} 标签:{}'.format(
                                r['code'], r['name'], r.get('fq_score', 0),
                                r.get('total', 0), r.get('pe', 0) or 0,
                                r.get('qv_label', '')))

    elif st.session_state.results is not None and st.session_state.results.empty:
        st.warning('未筛选出符合条件的股票，请调整左侧参数后重试')


if __name__ == '__main__':
    main()
