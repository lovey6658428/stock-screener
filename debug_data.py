"""
诊断脚本：检查各 AKShare 接口返回数据是否正常
"""
import akshare as ak
import pandas as pd

print('AKShare 版本:', ak.__version__)
print('=' * 60)

# ── 1. 股票列表 ──
print('\n[1] stock_info_a_code_name() ...')
try:
    df1 = ak.stock_info_a_code_name()
    print('  行数:', len(df1))
    print('  列名:', list(df1.columns))
    print('  前3行:')
    print(df1.head(3).to_string())
except Exception as e:
    print('  ❌ 报错:', e)

# ── 2. 季度财报 ──
print('\n[2] stock_yjbb_em(date="20260331") ...')
try:
    df2 = ak.stock_yjbb_em(date='20260331')
    print('  行数:', len(df2))
    print('  列名:', list(df2.columns))
    print('  前3行:')
    print(df2.head(3).to_string())
except Exception as e:
    print('  ❌ 报错:', e)

# 换个日期试试
print('\n[2b] stock_yjbb_em(date="20251231") ...')
try:
    df2b = ak.stock_yjbb_em(date='20251231')
    print('  行数:', len(df2b))
    print('  列名:', list(df2b.columns))
    print('  前3行:')
    print(df2b.head(3).to_string())
except Exception as e:
    print('  ❌ 报错:', e)

# ── 3. 实时行情 ──
print('\n[3] stock_zh_a_spot_em() ...')
try:
    df3 = ak.stock_zh_a_spot_em()
    print('  行数:', len(df3))
    print('  列名:', list(df3.columns))
    print('  前3行:')
    print(df3.head(3).to_string())
except Exception as e:
    print('  ❌ 报错:', e)

# ── 4. 历史K线测试 ──
print('\n[4] stock_zh_a_hist(symbol="000001", ...) ...')
try:
    df4 = ak.stock_zh_a_hist(symbol='000001', period='daily',
                              start_date='20260101', end_date='20260510', adjust='qfq')
    print('  行数:', len(df4))
    print('  列名:', list(df4.columns))
    print('  最后3行:')
    print(df4.tail(3).to_string())
except Exception as e:
    print('  ❌ 报错:', e)

print('\n' + '=' * 60)
print('诊断完成，把以上输出发给我')
