#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AKQuant 回测指标全中文化翻译与通俗备注格式化模块。
职责：将 AKQuant 原始英文 metrics_df 转换为带中文名称、单位换算及好坏参考标准的易读成绩单。
"""

from __future__ import annotations

from typing import Any
import pandas as pd

# 字段映射字典：英文指标名 -> (中文名称, 格式化类型, 通俗含义与好坏参考备注)
# 格式化类型：raw(原样), int(整数), money(元), pct100(已是百分数加%), ratio_pct(小数乘100加%), float2(两位小数), float3(三位小数)
METRIC_CN_SPECS: dict[str, tuple[str, str, str]] = {
    # 1. 时间与样本概况
    "start_time": ("回测起始时间", "raw", "首根 K 线收盘时间"),
    "end_time": ("回测结束时间", "raw", "最后一根 K 线收盘时间"),
    "duration": ("自然日总跨度", "raw", "包含周末与节假日的日历跨度"),
    "total_bars": ("总交易天数", "int", "实际开盘交易的日 K 线总根数"),
    "exposure_time_pct": ("资金在场时间占比", "pct100", "持仓天数占比（其余时间为触发空仓休息避险）"),

    # 2. 账户资金与核心收益
    "initial_market_value": ("初始投入本金", "money", "回测起点的账户总资金"),
    "end_market_value": ("期末账户总资产", "money", "回测结束时的现金 + 持仓总市值"),
    "total_pnl": ("累计净盈亏", "money", "期末总资产 - 初始本金（已扣除全部手续费）"),
    "unrealized_pnl": ("当前持仓浮盈亏", "money", "期末尚未卖出的持仓账面盈亏"),
    "total_return_pct": ("累计总收益率", "pct100", "整个回测期间的总回报率"),
    "annualized_return": ("年化复合收益率", "ratio_pct", "折算成每年的平均复利增速（核心收益指标）"),
    "total_commission": ("累计缴纳手续费", "money", "买卖总共交给券商/印花的交易成本（越低越省）"),

    # 3. 风险与回撤指标（保命必看）
    "max_drawdown": ("最大回撤(小数)", "float3", "同下方最大回撤百分比的小数形式"),
    "max_drawdown_pct": ("最大回撤幅度", "pct100", "从历史最高资产往下最多跌去多少（越小越稳，<20%佳）"),
    "max_drawdown_value": ("最大回撤金额", "money", "账面从最高峰往下最多缩水过多少钱"),
    "volatility": ("年化波动率", "ratio_pct", "资产净值上下颠簸的剧烈程度（越低拿得越安稳）"),
    "ulcer_index": ("溃疡指数", "ratio_pct", "综合衡量回撤有多深、套牢有多久（越小越不熬人）"),
    "var_95": ("95%日风险价值(VaR)", "ratio_pct", "95% 的正常交易日里，单日跌幅不会超过该幅度"),
    "var_99": ("99%日风险价值(VaR)", "ratio_pct", "99% 的交易日里，单日跌幅不会超过该幅度"),
    "cvar_95": ("95%极端平均亏损(CVaR)", "ratio_pct", "一旦撞上最差 5% 的大跌日，平均一天会亏多少"),
    "cvar_99": ("99%黑天鹅平均亏损", "ratio_pct", "一旦撞上最差 1% 的极端暴跌日，平均一天会亏多少"),

    # 4. 风险收益性价比（专业评级核心）
    "sharpe_ratio": ("夏普比率", "float2", "每承受1份波动换多少超额收益（>1.0良好，>1.5优秀，<0差）"),
    "sortino_ratio": ("索提诺比率", "float2", "只惩罚下跌波动的夏普比率（>1.0良好，>1.5优秀）"),
    "calmar_ratio": ("卡尔玛比率", "float2", "年化收益率 ÷ 最大回撤（>1.0代表年化收益跑赢最大回撤）"),
    "profit_factor": ("盈亏因子(总盈/总亏)", "float2", "总毛利 ÷ 总毛损（>1.0赚钱，>1.5稳健，>2.0极佳）"),
    "upi": ("溃疡绩效指数(UPI)", "float2", "收益 ÷ 溃疡指数（越高说明赚钱过程越不揪心）"),
    "equity_r2": ("资金曲线平滑度(R²)", "float2", "0~1之间，越接近 1.0 说明资产像斜线一样稳步右上爬坡"),
    "std_error": ("资金曲线标准误差", "money", "资产曲线偏离理想直线的上下抖动金额"),
    "sqn": ("系统质量指数(SQN)", "float2", "策略综合稳定性评分（>1.6合格可交易，>2.5优秀，<1难稳定）"),
    "kelly_criterion": ("凯利公式理论仓位", "ratio_pct", "数学最优下注比例参考（<=0代表当前期望偏弱需轻仓）"),

    # 5. 交易笔数、胜率与盈亏分布
    "closed_trade_count": ("已平仓完整交易笔数", "int", "一买一卖彻底结清的回合总数"),
    "execution_count": ("委托成交总次数", "int", "每次买进、加减仓、卖出的单边成交累计次数"),
    "open_position_count": ("期末仍持仓标的数", "int", "回测结束当天手里还拿着几只标的"),
    "winning_trades": ("赚钱交易笔数", "int", "平仓后净盈利的笔数"),
    "losing_trades": ("亏钱交易笔数", "int", "平仓后净亏损的笔数"),
    "win_rate": ("交易胜率", "pct100", "赚钱笔数占比（趋势策略通常 40%~55%，靠赚大亏小赢）"),
    "loss_rate": ("交易败率", "pct100", "亏钱笔数占比（100% - 胜率）"),
    "total_profit": ("盈利单累计毛利", "money", "所有赚钱交易加起来总共赚了多少"),
    "total_loss": ("亏损单累计毛损", "money", "所有亏钱交易加起来总共赔了多少"),
    "avg_pnl": ("平均每笔净盈亏", "money", "平摊到每一笔交易上的平均净赚金额"),
    "avg_return_pct": ("平均每笔收益率", "pct100", "每笔交易平均赚/亏几个百分点"),
    "avg_trade_bars": ("平均持仓天数", "float2", "每笔交易平均拿在手里几个交易日"),
    "avg_profit": ("盈利时平均每笔赚", "money", "看对的时候，平均一笔赚多少钱"),
    "avg_profit_pct": ("盈利时平均单笔涨幅", "pct100", "看对的时候，平均一笔涨百分之几（应显著大于下方平均亏损）"),
    "avg_winning_trade_bars": ("盈利单平均持仓天数", "float2", "赚钱的单子平均拿了几天（越大说明越拿得住牛股）"),
    "avg_loss": ("亏损时平均每笔亏", "money", "看错的时候，平均一笔赔多少钱"),
    "avg_loss_pct": ("亏损时平均单笔跌幅", "pct100", "看错的时候，平均亏几个点止损（绝对值越小说明止损越果断）"),
    "avg_losing_trade_bars": ("亏损单平均持仓天数", "float2", "亏钱的单子平均几天砍掉（应显著小于盈利单天数，不死扛）"),
    "largest_win": ("历史最大单笔暴赚", "money", "最爽的一笔单子赚了多少钱"),
    "largest_win_pct": ("历史最大单笔涨幅", "pct100", "最牛的一波持仓吃了多少涨幅"),
    "largest_win_bars": ("最大盈利单持仓天数", "int", "最赚钱的那笔拿了多少个交易日"),
    "largest_loss": ("历史最大单笔亏损", "money", "最惨的一笔单子亏了多少钱"),
    "largest_loss_pct": ("历史最大单笔跌幅", "pct100", "跌得最狠的一笔亏了百分之几"),
    "largest_loss_bars": ("最大亏损单持仓天数", "int", "亏得最多的那笔拿了多少个交易日"),
    "max_wins": ("最高连胜纪录", "int", "最多连续几笔交易一直赚钱"),
    "max_losses": ("最高连败纪录", "int", "最多连续几笔交易一直止损（考验实盘心态承受力）"),

    # 6. 杠杆与保证金安全
    "max_leverage": ("最高仓位/杠杆使用率", "ratio_pct", "<=100% 代表纯自有资金现货，未借钱加杠杆"),
    "min_margin_level": ("最低保证金安全线", "float2", "期货/融资风控指标，现货交易恒 >= 1.0"),
}


def _format_value(val: Any, fmt_kind: str) -> str:
    """根据指标物理含义格式化数值与单位，消除纯小数的阅读门槛。"""
    if val is None:
        return "-"
    try:
        if fmt_kind == "raw":
            return str(val)
        num = float(val)
        if fmt_kind == "int":
            return f"{int(round(num))}"
        if fmt_kind == "money":
            return f"{num:,.2f} 元"
        if fmt_kind == "pct100":
            return f"{num:+.2f}%" if num < 0 else f"{num:.2f}%"
        if fmt_kind == "ratio_pct":
            pct = num * 100.0
            return f"{pct:+.2f}%" if pct < 0 else f"{pct:.2f}%"
        if fmt_kind == "float3":
            return f"{num:.3f}"
        return f"{num:.2f}"
    except (ValueError, TypeError):
        return str(val)


def print_metrics_cn(result: Any, title: str = "AKQuant 回测成绩单（中文详解版）") -> None:
    """
    将 AKQuant 回测结果对象打印为带中文名称、格式化单位及通俗备注的对照表。
    若未来 AKQuant 新增未知指标字段，也会自动原样保留在末尾，绝不丢数据。
    """
    metrics_df = getattr(result, "metrics_df", None)
    if not isinstance(metrics_df, pd.DataFrame):
        print(getattr(result, "metrics", result))
        return

    print(f"\n================ {title} ================")
    rows: list[dict[str, str]] = []
    seen_keys: set[str] = set()

    # 按逻辑分组顺序优先输出已知指标，阅读动线比原始杂乱顺序清晰得多
    for key, (cn_name, fmt_kind, note) in METRIC_CN_SPECS.items():
        if key in metrics_df.index:
            raw_val = metrics_df.loc[key, "value"]
            seen_keys.add(key)
            rows.append({
                "中文指标": cn_name,
                "指标数值": _format_value(raw_val, fmt_kind),
                "原字段名": key,
                "通俗含义与参考标准": note,
            })

    # 兜底保留未在字典中登记的新版本字段
    for key in metrics_df.index:
        if key not in seen_keys:
            rows.append({
                "中文指标": str(key),
                "指标数值": str(metrics_df.loc[key, "value"]),
                "原字段名": str(key),
                "通俗含义与参考标准": "引擎扩展指标",
            })

    out_df = pd.DataFrame(rows)
    print(out_df.to_string(index=False))
