# 导入函数库
from jqdata import *
import pandas as pd
import numpy as np

def initialize(context):
    set_benchmark('000300.XSHG')
    set_option('use_real_price', True)
    log.info('=== 002202 金风科技 均值回归策略 初始化 ===')

    set_order_cost(OrderCost(
        close_tax=0.001,
        open_commission=0.0003,
        close_commission=0.0003,
        min_commission=5
    ), type='stock')

    g.stocks = ['002202.XSHE', '002772.XSHE', '002812.XSHE']
    g.ma_period = 20                            # 均值周期
    g.bb_period = 20                            # 布林带周期
    g.bb_std = 2.0                              # 布林带标准差倍数
    g.rsi_period = 14                           # RSI 周期
    g.rsi_oversold = 30                         # RSI 超卖线（买入区域）
    g.rsi_overbought = 65                       # RSI 超买线（卖出区域）
    g.deviation_threshold = -0.05               # 偏离均线幅度阈值（-5%）
    g.first_buy_ratio = 0.3                     # 首次建仓比例
    g.add_buy_ratio = 0.2                       # 加仓比例
    g.add_buy_step = -0.08                      # 加仓间隔（再跌3%补仓）
    g.stop_loss_pct = -0.30                     # 止损线
    g.take_profit_pct = 0.20                    # 止盈线
    g.max_position_ratio = 1                    # 单股最大仓位比例

    # 每只股票的独立状态
    for s in g.stocks:
        setattr(g, 'last_add_price_%s' % s, 0)

    run_daily(before_market_open, time='before_open', reference_security='000300.XSHG')
    run_daily(market_open, time='open', reference_security='000300.XSHG')
    run_daily(after_market_close, time='after_close', reference_security='000300.XSHG')


def before_market_open(context):
    """开盘前：检查各持仓盈亏预警"""
    log.info('>>> 盘前准备 ' + str(context.current_dt.date()))

    for stock in g.stocks:
        position = context.portfolio.positions[stock]
        if position.closeable_amount > 0:
            avg_cost = position.avg_cost
            ref_price = get_current_data()[stock].day_open
            profit_pct = (ref_price - avg_cost) / avg_cost
            log.info('%s | 持仓 %d股 | 均价: %.2f | 浮动: %.2f%%' %
                     (stock, position.closeable_amount, avg_cost, profit_pct * 100))

            if profit_pct <= g.stop_loss_pct:
                log.info('  ⚠️ %s 已触及止损线' % stock)
            elif profit_pct >= g.take_profit_pct:
                log.info('  ✓ %s 已触及止盈线' % stock)


def market_open(context):
    """盘中交易：均值回归信号，轮动多只股票"""
    log.info('>>> 盘中交易 ' + str(context.current_dt.time()))

    for stock in g.stocks:
        # ── 1. 获取数据 ──
        lookback = max(g.ma_period, g.bb_period, g.rsi_period) + 10
        df = attribute_history(stock, lookback, '1d',
                               ['close', 'volume', 'high', 'low'], df=True)

        if df is None or len(df) < g.ma_period:
            continue

        close = pd.Series(df['close'].values, index=df.index)
        volume = pd.Series(df['volume'].values, index=df.index)
        current_price = float(close.iloc[-1])

        # ── 2. 计算技术指标 ──

        # 移动均线
        ma = float(close.rolling(g.ma_period).mean().iloc[-1])
        price_deviation = (current_price - ma) / ma

        # 布林带
        bb_mid = float(close.rolling(g.bb_period).mean().iloc[-1])
        bb_std_val = float(close.rolling(g.bb_period).std().iloc[-1])
        bb_upper = bb_mid + g.bb_std * bb_std_val
        bb_lower = bb_mid - g.bb_std * bb_std_val
        bb_position = (current_price - bb_lower) / (bb_upper - bb_lower) if bb_upper != bb_lower else 0.5

        # RSI
        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        avg_gain = float(gain.ewm(alpha=1.0 / g.rsi_period, adjust=False).mean().iloc[-1])
        avg_loss = float(loss.ewm(alpha=1.0 / g.rsi_period, adjust=False).mean().iloc[-1])
        rsi = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss) if avg_loss > 0 else 100.0

        # 波动率
        returns = close.pct_change().dropna()
        vol_20d = float(returns.tail(20).std())
        vol_60d = float(returns.tail(60).std()) if len(returns) >= 60 else vol_20d

        # 成交量
        avg_vol_20 = float(volume.rolling(20).mean().iloc[-1])
        latest_vol = float(volume.iloc[-1])

        # 布林带位置
        at_lower_band = bb_position < 0.2
        at_upper_band = bb_position > 0.8

        # ── 3. 买入信号 ──
        oversold = rsi < g.rsi_oversold
        deviated_enough = price_deviation < g.deviation_threshold
        vol_cooling = latest_vol < avg_vol_20 * 1.5
        low_vol_env = vol_20d < vol_60d * 1.3

        buy_signal = (
            (oversold or at_lower_band) and
            deviated_enough and
            vol_cooling and
            low_vol_env
        )

        # ── 4. 卖出信号 ──
        reverted = price_deviation >= 0.0
        overbought = rsi > g.rsi_overbought
        hit_upper = at_upper_band and rsi > 55
        sell_signal = reverted or overbought or hit_upper

        # 加仓信号
        position = context.portfolio.positions[stock]
        last_add = getattr(g, 'last_add_price_%s' % stock)
        can_add = (
            position.closeable_amount > 0 and
            last_add > 0 and
            (current_price - last_add) / last_add < g.add_buy_step and
            rsi < 40 and
            at_lower_band
        )

        # ── 5. 执行交易 ──
        cash = context.portfolio.available_cash
        stock_name = stock[:6]

        if sell_signal and position.closeable_amount > 0:
            log.info('>>> 🔴 %s 卖出 <<<' % stock_name)
            log.info('回归均线: %s | RSI超买: %s | 触及上轨: %s | 偏离度: %.1f%%' %
                     (reverted, overbought, at_upper_band, price_deviation * 100))
            order_target(stock, 0)
            setattr(g, 'last_add_price_%s' % stock, 0)

        elif buy_signal and position.closeable_amount == 0:
            buy_cash = min(cash * g.first_buy_ratio, cash)
            if buy_cash > 5000:
                log.info('>>> 🟢 %s 买入 <<<' % stock_name)
                log.info('RSI: %.1f | 偏离度: %.1f%% | 布林位置: %.1f%% | 价格: %.2f | MA20: %.2f' %
                         (rsi, price_deviation * 100, bb_position * 100, current_price, ma))
                order_value(stock, buy_cash)
                setattr(g, 'last_add_price_%s' % stock, current_price)

        elif can_add:
            current_ratio = position.value / context.portfolio.total_value if context.portfolio.total_value > 0 else 0
            if current_ratio < g.max_position_ratio:
                add_cash = min(cash * g.add_buy_ratio, cash)
                if add_cash > 5000:
                    log.info('>>> 🔵 %s 补仓 <<<' % stock_name)
                    log.info('上次加仓价: %.2f | 现价: %.2f | 再跌: %.1f%% | RSI: %.1f' %
                             (last_add, current_price,
                              (current_price - last_add) / last_add * 100, rsi))
                    order_value(stock, add_cash)
                    setattr(g, 'last_add_price_%s' % stock, current_price)

        # ── 6. 止损止盈 ──
        if position.closeable_amount > 0:
            avg_cost = position.avg_cost
            profit_pct = (current_price - avg_cost) / avg_cost

            if profit_pct <= g.stop_loss_pct:
                log.info('>>> ⚠️ %s 止损！亏损 %.2f%%' % (stock_name, profit_pct * 100))
                order_target(stock, 0)
                setattr(g, 'last_add_price_%s' % stock, 0)
            elif profit_pct >= g.take_profit_pct:
                log.info('>>> ✓ %s 止盈！盈利 %.2f%%' % (stock_name, profit_pct * 100))
                order_target(stock, 0)
                setattr(g, 'last_add_price_%s' % stock, 0)

        # ── 7. 状态日志 ──
        if position.closeable_amount > 0:
            log.info('%s | 收盘: %.2f | MA20: %.2f | 偏离: %.1f%% | 布林: %.1f%% | RSI: %.1f | 浮盈: %.2f%%' %
                     (stock_name, current_price, ma, price_deviation * 100, bb_position * 100,
                      rsi, (current_price - position.avg_cost) / position.avg_cost * 100))
        else:
            log.info('%s | 收盘: %.2f | MA20: %.2f | 偏离: %.1f%% | 布林: %.1f%% | RSI: %.1f | 空仓' %
                     (stock_name, current_price, ma, price_deviation * 100, bb_position * 100, rsi))


def after_market_close(context):
    """收盘后：统计当日成交与各持仓收益"""
    log.info('>>> 盘后统计 ' + str(context.current_dt.date()))

    trades = get_trades()
    if trades:
        for _trade in trades.values():
            log.info('成交记录：%s' % _trade)
    else:
        log.info('当日无成交')

    has_position = False
    for stock in g.stocks:
        position = context.portfolio.positions[stock]
        if position.closeable_amount > 0:
            has_position = True
            log.info('持仓 %s: %d股 | 均价: %.2f | 市值: %.0f | 浮盈: %.2f%%' %
                     (stock, position.closeable_amount, position.avg_cost,
                      position.value,
                      (position.price - position.avg_cost) / position.avg_cost * 100))

    if not has_position:
        log.info('当前空仓')

    log.info('账户总值: %.0f | 可用现金: %.0f' %
             (context.portfolio.total_value, context.portfolio.available_cash))
    log.info('#' * 60)
