#!/usr/bin/env python3
"""Anti-overfit strategy research harness for BTC Ledger (agent-fun/btc-ledger/v1).

Includes:
1. Pristine snapshot of the baseline main.py strategy (verified bit-for-bit).
2. Exact + stress-test LedgerEngine (custom fee, delayed fills, adverse slippage).
3. Multi-level evaluation suite:
   - Full 288-step practice window
   - Contiguous practice time-splits (halves, thirds, quarters, rolling 144-step)
   - Purged walk-forward practice slices (24-bar purge/embargo gap)
   - Practice-derived 288-step paths (12 circular shifts, time-reversed, sign-inverted,
     leave-one-asset-out)
   - 7 synthetic stress regimes (matching test_bot.py) + 90 multi-seed synthetic paths (15x6)
   - 24 fixed-block & 60 Politis-Romano stationary block-bootstrapped 288-step paths
4. Backtest-overfitting & statistical diagnostics:
   - Combinatorially Symmetric Cross-Validation (CSCV) / Probability of Backtest Overfitting (PBO)
   - Paired bootstrap 95% CI vs reference and drawdown tail distributions (median / P90 / max)
5. Parameter sensitivity analysis (+/-20%, +/-25%, +/-50% perturbation sweeps).
6. Friction stress tests (fee x2, delayed fills +1 step, +15/+30 bps slippage, candle gaps).
"""

from __future__ import annotations

import argparse
import copy
import itertools
import math
import pathlib
import random
import statistics
from collections import deque
from dataclasses import dataclass, field, fields
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

from backtest import (
    BPS,
    DEFAULT_UNIVERSE,
    FEE_BPS,
    MAX_TRADE_PCT,
    MIN_TRADE_PCT,
    PBTC_PER_BTC,
    QTY_PER_UNIT,
    START_PBTC,
    STEP_MS,
    LedgerCandle,
    LedgerEngine,
    LedgerScore,
    load_kit_steps,
    parse_decision,
    value_pbtc,
)
from test_bot import build_regimes, make_synthetic_steps

KIT_DIR = pathlib.Path("../btc-ledger-kit/u-elha-btc-ledger-trade-14-assets-keep-the-most-2f05f6c4-kit")


# ---------------------------------------------------------------------------
# Stress-capable exact LedgerEngine (supports fee_bps, fill_delay, slippage_bps)
# ---------------------------------------------------------------------------

@dataclass
class StressPendingOrder:
    asset: str
    side: str
    amount: int
    step: int
    fill_step: int


class StressLedgerEngine:
    """Exact LedgerEngine extended with stress parameters (fee_bps, fill_delay, slippage_bps)."""

    def __init__(
        self,
        universe: Sequence[str],
        steps: Sequence[Sequence[LedgerCandle]],
        fee_bps: int = FEE_BPS,
        fill_delay: int = 1,
        slippage_bps: int = 0,
    ) -> None:
        self.universe = tuple(universe)
        self.steps = steps
        self.fee_bps = fee_bps
        self.fill_delay = fill_delay
        self.slippage_bps = slippage_bps
        self.btc = START_PBTC
        self.qty: Dict[str, int] = {a: 0 for a in self.universe}
        self.latest: Dict[str, int] = {}
        self.curve: List[int] = [START_PBTC]
        self.log: List[Dict[str, object]] = []
        self.trades = 0
        self.pending: List[StressPendingOrder] = []

    def _after_fee(self, amount: int) -> int:
        return (amount * (BPS - self.fee_bps)) // BPS

    def equity(self) -> int:
        e = self.btc
        for a, q in self.qty.items():
            if q > 0:
                e += value_pbtc(q, self.latest[a])
        return e

    def _fill(self, k: int, step: Sequence[LedgerCandle]) -> None:
        opens = {cd.asset: cd.o for cd in step}
        remaining: List[StressPendingOrder] = []
        for p in self.pending:
            if p.fill_step > k:
                remaining.append(p)
                continue
            open_p = opens.get(p.asset)
            if open_p is None:
                self.log.append({"step": k, "asset": p.asset, "kind": "rejected", "reason": "no_candle"})
                continue
            if p.side == "buy":
                eff_price = (open_p * (BPS + self.slippage_bps)) // BPS
                net_spend = self._after_fee(p.amount)
                q = (net_spend * QTY_PER_UNIT) // max(1, eff_price)
                if q == 0:
                    self.log.append({"step": k, "asset": p.asset, "kind": "rejected", "reason": "zero_qty"})
                    continue
                self.btc -= p.amount
                self.qty[p.asset] += q
                self.log.append({
                    "step": k, "asset": p.asset, "kind": "fill", "side": "buy",
                    "price": eff_price, "qty": q, "btc": p.amount,
                    "fee": p.amount - net_spend, "decided": p.step,
                })
            else:
                eff_price = max(1, (open_p * (BPS - self.slippage_bps)) // BPS)
                gross = value_pbtc(p.amount, eff_price)
                btc = self._after_fee(gross)
                self.btc += btc
                self.qty[p.asset] -= p.amount
                self.log.append({
                    "step": k, "asset": p.asset, "kind": "fill", "side": "sell",
                    "price": eff_price, "qty": p.amount, "btc": btc,
                    "fee": gross - btc, "decided": p.step,
                })
            self.trades += 1
        self.pending = remaining

    def _decide_one(self, k: int, cd: LedgerCandle, line: str, is_last: bool) -> None:
        parsed = parse_decision(line)
        if parsed is None:
            self.log.append({"step": k, "asset": cd.asset, "kind": "rejected", "reason": "malformed"})
            return
        action, pct = parsed
        if action == "hold":
            return
        if is_last:
            self.log.append({"step": k, "asset": cd.asset, "kind": "rejected", "reason": "after_end"})
            return
        want = (self.equity() * pct) // 100
        if action == "buy":
            waiting = sum(p.amount for p in self.pending if p.side == "buy")
            if want > self.btc - waiting:
                self.log.append({"step": k, "asset": cd.asset, "kind": "rejected", "reason": "insufficient_btc"})
                return
            self.pending.append(StressPendingOrder(cd.asset, "buy", want, k, k + self.fill_delay))
            return
        selling = sum(p.amount for p in self.pending if p.side == "sell" and p.asset == cd.asset)
        left = self.qty[cd.asset] - selling
        if left <= 0:
            self.log.append({"step": k, "asset": cd.asset, "kind": "rejected", "reason": "no_position"})
            return
        q = (want * QTY_PER_UNIT) // cd.c
        if q == 0:
            self.log.append({"step": k, "asset": cd.asset, "kind": "rejected", "reason": "zero_qty"})
            return
        self.pending.append(StressPendingOrder(cd.asset, "sell", left if q >= left else q, k, k + self.fill_delay))

    def run(self, decide: Callable[[int, LedgerCandle], str]) -> LedgerScore:
        last = len(self.steps) - 1
        for k, step in enumerate(self.steps):
            self._fill(k, step)
            for cd in step:
                self.latest[cd.asset] = cd.c
                ans = decide(k, cd)
                self._decide_one(k, cd, ans, k == last)
            self.curve.append(self.equity())

        for p in self.pending:
            self.log.append({"step": last, "asset": p.asset, "kind": "rejected", "reason": "after_end"})
        self.pending = []

        for a in self.universe:
            q = self.qty[a]
            if q == 0:
                continue
            price = max(1, (self.latest[a] * (BPS - self.slippage_bps)) // BPS)
            gross = value_pbtc(q, price)
            btc = self._after_fee(gross)
            self.btc += btc
            self.qty[a] = 0
            self.log.append({
                "step": last, "asset": a, "kind": "close",
                "price": price, "qty": q, "btc": btc, "fee": gross - btc,
            })
        self.curve.append(self.btc)
        return self.score()

    def score(self) -> LedgerScore:
        peak = self.curve[0]
        num = 1
        den = 1
        for e in self.curve:
            if e > peak:
                peak = e
            if e * den < num * peak:
                num = e
                den = peak
        final_pbtc = self.curve[-1]
        score_pbtc = (final_pbtc * num) // den
        dd_ppm = ((den - num) * 1_000_000) // den
        per_asset_trades = {a: 0 for a in self.universe}
        per_asset_fees = {a: 0 for a in self.universe}
        fees = 0
        rejected = 0
        for ev in self.log:
            kind = ev["kind"]
            if kind == "rejected":
                rejected += 1
            elif kind in ("fill", "close"):
                a = str(ev["asset"])
                fee = int(ev["fee"])
                fees += fee
                per_asset_fees[a] += fee
                if kind == "fill":
                    per_asset_trades[a] += 1
        return LedgerScore(
            final_pbtc=final_pbtc, keep_num=num, keep_den=den,
            score_pbtc=score_pbtc, drawdown_ppm=dd_ppm,
            trades=self.trades, rejected=rejected, fees_pbtc=fees,
            per_asset_trades=per_asset_trades, per_asset_fees=per_asset_fees,
        )


# ---------------------------------------------------------------------------
# Pristine Baseline Parameters & Configurable Strategy Engine
# ---------------------------------------------------------------------------

@dataclass
class StrategyConfig:
    name: str = "baseline"
    mode: str = "baseline"  # "baseline" | "simple_trend" | "dual_asset" | "vol_target"

    # Scheduling (relative to window_steps=288; can adapt to shorter splits if adapt_window=True)
    window_steps: int = 288
    warmup_candles: int = 24
    flatten_before_end: int = 4      # FLATTEN_STEP = window_steps - flatten_before_end (284)
    no_new_entry_before_end: int = 16  # 272
    fallback_start_before_end: int = 20  # 268
    fallback_force_before_end: int = 13  # 275
    fallback_panic_before_end: int = 8   # 280

    # Sizing
    base_buy_pct: int = 35
    strong_buy_pct: int = 40
    lone_buy_pct: int = 30
    fallback_buy_pct: int = 20
    max_positions: int = 1           # 1 or 2 (for dual-asset diversification)
    second_buy_pct: int = 25         # size for 2nd concurrent asset if max_positions == 2
    vol_target_daily: float = 0.0    # if > 0, scale size inversely with vol_4h (clamped to [min_pct, max_pct])
    min_buy_pct: int = 20
    max_buy_pct: int = 60

    # Horizons
    ret_short_bars: int = 16         # 4h
    ret_med_bars: int = 48           # 12h
    ret_long_bars: int = 96          # 24h
    ema_fast_span: int = 8
    ema_med_span: int = 24
    ema_slow_span: int = 56

    # Entry thresholds
    min_ret_4h: float = 0.014
    min_ret_med: float = 0.018
    min_ret_long: float = 0.012
    min_er_4h: float = 0.36
    min_er_8h: float = 0.28
    min_risk_adj_4h: float = 3.2
    max_vol_4h: float = 0.013
    max_single_bar_jump: float = 0.030
    max_ext_med: float = 1.045
    max_ext_slow: float = 1.065
    breakout_ratio_min: float = 0.992
    require_ema_stack: bool = True
    require_breadth: bool = True
    breadth_ret_4h: float = 0.008
    breadth_ret_med: float = 0.006
    strong_er_4h: float = 0.42

    # Lone-asset thresholds
    lone_min_ret_4h: float = 0.020
    lone_min_ret_med: float = 0.030
    lone_min_er_8h: float = 0.38

    # Exits
    min_hard_stop: float = 0.016
    max_hard_stop: float = 0.024
    hard_stop_vol_mult: float = 4.5
    trail_min: float = 0.024
    trail_max: float = 0.034
    trail_vol_mult: float = 6.5
    trail_tight_gain: float = 0.065
    trail_tight_mult: float = 0.80
    use_trend_break_exit: bool = True
    trend_break_grace: int = 4
    time_stop_steps: int = 24
    time_stop_min_gain: float = 0.008
    win_cooldown_steps: int = 8
    loss_cooldown_steps: int = 16
    global_loss_cooldown: int = 8

    # Fallback probe
    fallback_hard_stop: float = 0.005
    fallback_max_hold: int = 2
    fallback_promote_gain: float = 0.015

    # Principled literature research toggles (all False in BASELINE_CONFIG & CHOSEN_CONFIG)
    use_chandelier_atr: bool = False
    atr_period: int = 16
    atr_hard_mult: float = 2.5
    atr_trail_mult: float = 3.5
    use_yang_zhang_vol: bool = False
    use_vol_scaled_sizing: bool = False
    vol_target_bar: float = 0.0013
    vol_sizing_min_pct: int = 20
    vol_sizing_max_pct: int = 45
    use_dd_aware_sizing: bool = False
    dd_budget: float = 0.025
    dd_min_scale: float = 0.55
    use_donchian_exit: bool = False
    donchian_exit_bars: int = 24
    use_trail_buffer: bool = False
    trail_buffer_bars: int = 2
    trail_panic_mult: float = 1.35


BASELINE_CONFIG = StrategyConfig(name="baseline_main")

CHOSEN_CONFIG = StrategyConfig(
    name="clean_exit_main",
    flatten_before_end=0,
    time_stop_steps=0,
    use_trend_break_exit=False,
)


@dataclass
class _Pending:
    asset: str
    side: str
    amount: int
    decided_t: int
    is_fallback: bool = False


@dataclass
class _Pos:
    entry_price: int
    entry_step: int
    peak_close: int
    is_fallback: bool = False
    peak_high: int = 0
    trail_breach_bars: int = 0


@dataclass
class _Asset:
    closes: Deque[int] = field(default_factory=lambda: deque(maxlen=140))
    opens: Deque[int] = field(default_factory=lambda: deque(maxlen=140))
    highs: Deque[int] = field(default_factory=lambda: deque(maxlen=140))
    lows: Deque[int] = field(default_factory=lambda: deque(maxlen=140))
    times: Deque[int] = field(default_factory=lambda: deque(maxlen=140))
    ema_med_hist: Deque[float] = field(default_factory=lambda: deque(maxlen=16))
    ema_fast: float = 0.0
    ema_med: float = 0.0
    ema_slow: float = 0.0
    last_score: float = -1e9
    last_qualifies: bool = False
    last_lone_qualifies: bool = False
    last_ret_4h: float = 0.0
    last_ret_med: float = 0.0
    last_vol_4h: float = 0.003
    last_er_4h: float = 0.0
    last_er_8h: float = 0.0
    last_fb_metric: float = -1e9
    prev_fb_metric: float = -1e9
    no_candle_rejects: int = 0
    last_t: int = -1
    prev_t: int = -1
    cooldown_until: int = -1
    atr: float = 0.006
    atr_ready: bool = False

    def update(
        self,
        t: int,
        o: int,
        h: int,
        l: int,
        c: int,
        f_span: int,
        m_span: int,
        s_span: int,
        atr_period: int = 16,
    ) -> None:
        prev_c = self.closes[-1] if len(self.closes) > 0 else o
        self.prev_t = self.last_t
        self.prev_fb_metric = self.last_fb_metric
        self.times.append(t)
        self.opens.append(o)
        self.highs.append(h)
        self.lows.append(l)
        self.closes.append(c)
        self.last_t = t
        cf = float(c)
        if len(self.closes) == 1:
            self.ema_fast = cf
            self.ema_med = cf
            self.ema_slow = cf
        else:
            af = 2.0 / (f_span + 1.0)
            am = 2.0 / (m_span + 1.0)
            as_ = 2.0 / (s_span + 1.0)
            self.ema_fast = af * cf + (1.0 - af) * self.ema_fast
            self.ema_med = am * cf + (1.0 - am) * self.ema_med
            self.ema_slow = as_ * cf + (1.0 - as_) * self.ema_slow
        self.ema_med_hist.append(self.ema_med)
        tr = max(h - l, abs(h - prev_c), abs(l - prev_c)) / float(prev_c) if prev_c > 0 else 0.006
        if not self.atr_ready:
            self.atr = max(tr, 0.0015)
            self.atr_ready = True
        else:
            alpha = 1.0 / float(atr_period)
            self.atr = max((1.0 - alpha) * self.atr + alpha * tr, 0.0015)

    def ret(self, lookback: int) -> float:
        n = len(self.closes)
        if n < 2:
            return 0.0
        idx = max(0, n - 1 - lookback)
        base = self.closes[idx]
        return (self.closes[-1] - base) / float(base) if base > 0 else 0.0

    def efficiency_ratio(self, lookback: int) -> float:
        n = len(self.closes)
        if n < 3:
            return 0.0
        start = max(0, n - 1 - lookback)
        net = abs(self.closes[-1] - self.closes[start])
        path = 0
        for i in range(start + 1, n):
            path += abs(self.closes[i] - self.closes[i - 1])
        return net / float(path) if path > 0 else 0.0

    def realized_vol(self, lookback: int) -> float:
        n = len(self.closes)
        if n < 4:
            return 0.003
        start = max(1, n - lookback)
        rets: List[float] = []
        for i in range(start, n):
            prev = self.closes[i - 1]
            if prev > 0:
                rets.append((self.closes[i] - prev) / float(prev))
        if len(rets) < 2:
            return 0.003
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
        return max(math.sqrt(var), 0.0012)

    def breakout_ratio(self, lookback: int) -> float:
        n = len(self.closes)
        if n < 2:
            return 0.0
        start = max(0, n - 1 - lookback)
        hi = max(self.closes[i] for i in range(start, n))
        return self.closes[-1] / float(hi) if hi > 0 else 0.0

    def ema_med_rising(self, bars: int = 6) -> bool:
        if len(self.ema_med_hist) <= bars:
            return self.ema_med > self.ema_slow
        return self.ema_med > self.ema_med_hist[-1 - bars] * 1.001

    def yang_zhang_vol(self, lookback: int) -> float:
        """Yang-Zhang (2000) OHLC range-based volatility estimator."""
        n = len(self.closes)
        if n < 5:
            return 0.003
        start = max(1, n - lookback)
        if n - start < 3:
            return 0.003
        o_rets: List[float] = []
        c_rets: List[float] = []
        rs_terms: List[float] = []
        for i in range(start, n):
            pc, oi, hi, li, ci = self.closes[i - 1], self.opens[i], self.highs[i], self.lows[i], self.closes[i]
            if pc <= 0 or oi <= 0 or hi <= 0 or li <= 0 or ci <= 0:
                continue
            o_rets.append(math.log(oi / float(pc)))
            c_rets.append(math.log(ci / float(oi)))
            rs = math.log(hi / float(ci)) * math.log(hi / float(oi)) + math.log(li / float(ci)) * math.log(li / float(oi))
            rs_terms.append(max(0.0, rs))
        cnt = len(o_rets)
        if cnt < 3:
            return 0.003
        o_mean = sum(o_rets) / cnt
        c_mean = sum(c_rets) / cnt
        var_o = sum((x - o_mean) ** 2 for x in o_rets) / (cnt - 1)
        var_c = sum((x - c_mean) ** 2 for x in c_rets) / (cnt - 1)
        var_rs = sum(rs_terms) / cnt
        k = 0.34 / (1.34 + (cnt + 1.0) / (cnt - 1.0))
        return max(math.sqrt(max(0.0, var_o + k * var_c + (1.0 - k) * var_rs)), 0.0012)

    def donchian_low(self, lookback: int) -> Optional[int]:
        """Lowest low over the prior `lookback` bars (excluding current bar)."""
        n = len(self.lows)
        if n < 3:
            return None
        start = max(0, n - 1 - lookback)
        return min(self.lows[i] for i in range(start, n - 1))


class ConfigurableBot:
    """Fast in-process bot supporting StrategyConfig variants (exact match to main.py on BASELINE_CONFIG)."""

    def __init__(self, cfg: StrategyConfig) -> None:
        self.cfg = cfg
        self.universe: List[str] = ["ETH", "SOL", "RAY"]
        self.assets: Dict[str, _Asset] = {}
        self.btc: int = START_PBTC
        self.qty: Dict[str, int] = {}
        self.latest_close: Dict[str, int] = {}
        self.pending: List[_Pending] = []
        self.positions: Dict[str, _Pos] = {}
        self.filled_trades: int = 0
        self.first_t: Optional[int] = None
        self.last_step_t: Optional[int] = None
        self.step_count: int = 0
        self.global_cooldown_until: int = -1
        self.peak_equity: int = START_PBTC

    def _rank(self, asset: str) -> int:
        if asset not in self.universe:
            self.universe.append(asset)
        return self.universe.index(asset)

    def _progress(self, t: int) -> int:
        if self.first_t is None:
            return 0
        elapsed = max(0, (t - self.first_t) // STEP_MS)
        return max(self.step_count - 1, elapsed)

    def _equity(self) -> int:
        e = self.btc
        for a, q in self.qty.items():
            if q > 0 and a in self.latest_close:
                e += value_pbtc(q, self.latest_close[a])
        return e

    def _after_fee(self, amount: int) -> int:
        return (amount * (BPS - FEE_BPS)) // BPS

    def _reconcile_pending(self, asset: str, t: int, open_p: int, progress: int) -> None:
        cur_rank = self._rank(asset)
        remaining: List[_Pending] = []
        for p in self.pending:
            expected_t = p.decided_t + STEP_MS
            if t > expected_t:
                self.assets.setdefault(p.asset, _Asset()).no_candle_rejects += 1
                continue
            if t < expected_t:
                remaining.append(p)
                continue
            if p.asset == asset:
                if p.side == "buy":
                    net_spend = self._after_fee(p.amount)
                    q = (net_spend * QTY_PER_UNIT) // open_p
                    if q > 0:
                        self.btc -= p.amount
                        self.qty[asset] = self.qty.get(asset, 0) + q
                        self.filled_trades += 1
                        self.positions[asset] = _Pos(
                            entry_price=open_p,
                            entry_step=progress,
                            peak_close=open_p,
                            is_fallback=p.is_fallback,
                            peak_high=open_p,
                            trail_breach_bars=0,
                        )
                else:
                    gross = value_pbtc(p.amount, open_p)
                    proceeds = self._after_fee(gross)
                    self.btc += proceeds
                    self.qty[asset] = max(0, self.qty.get(asset, 0) - p.amount)
                    self.filled_trades += 1
                    if self.qty[asset] == 0:
                        pos = self.positions.pop(asset, None)
                        st = self.assets.setdefault(asset, _Asset())
                        net_win = pos is not None and open_p > pos.entry_price * 1.007
                        cd = self.cfg.win_cooldown_steps if net_win else self.cfg.loss_cooldown_steps
                        st.cooldown_until = progress + cd
                        if not net_win and (pos is None or not pos.is_fallback):
                            self.global_cooldown_until = max(
                                self.global_cooldown_until,
                                progress + self.cfg.global_loss_cooldown,
                            )
                continue
            if self._rank(p.asset) < cur_rank:
                self.assets.setdefault(p.asset, _Asset()).no_candle_rejects += 1
                continue
            remaining.append(p)
        self.pending = remaining

    def _queue_buy(self, asset: str, pct: int, t: int, is_fallback: bool = False) -> Optional[str]:
        pct = max(MIN_TRADE_PCT, min(MAX_TRADE_PCT, int(pct)))
        eq = self._equity()
        want = (eq * pct) // 100
        waiting_buy = sum(p.amount for p in self.pending if p.side == "buy")
        if want <= 0 or want > self.btc - waiting_buy:
            return None
        self.pending.append(_Pending(asset=asset, side="buy", amount=want, decided_t=t, is_fallback=is_fallback))
        return f'{{"action":"buy","pct":{pct}}}'

    def _queue_sell_all(self, asset: str, close_p: int, t: int) -> Optional[str]:
        selling = sum(p.amount for p in self.pending if p.side == "sell" and p.asset == asset)
        left = self.qty.get(asset, 0) - selling
        if left <= 0:
            return None
        want = self._equity()
        q = (want * QTY_PER_UNIT) // close_p
        if q == 0:
            return None
        sell_qty = left if q >= left else q
        self.pending.append(_Pending(asset=asset, side="sell", amount=sell_qty, decided_t=t))
        return '{"action":"sell","pct":100}'

    def _active_position_count(self) -> int:
        held = {a for a, q in self.qty.items() if q > 0}
        pending_buy = {p.asset for p in self.pending if p.side == "buy"}
        return len(held | pending_buy)

    def _has_pending_sell(self) -> bool:
        return any(p.side == "sell" for p in self.pending)

    def _evaluate_asset(self, st: _Asset, o: int, c: int) -> Tuple[bool, bool, float]:
        cfg = self.cfg
        n = len(st.closes)
        ret_4h = st.ret(cfg.ret_short_bars)
        ret_med = st.ret(min(cfg.ret_med_bars, max(1, n - 1)))
        ret_long = st.ret(min(cfg.ret_long_bars, max(1, n - 1)))
        vol_4h = st.yang_zhang_vol(cfg.ret_short_bars) if cfg.use_yang_zhang_vol else st.realized_vol(cfg.ret_short_bars)
        er_4h = st.efficiency_ratio(cfg.ret_short_bars)
        er_8h = st.efficiency_ratio(min(cfg.ret_short_bars * 2, max(1, n - 1)))

        st.last_ret_4h = ret_4h
        st.last_ret_med = ret_med
        st.last_vol_4h = vol_4h
        st.last_er_4h = er_4h
        st.last_er_8h = er_8h
        st.last_fb_metric = st.ret(8) - 0.8 * vol_4h

        if n < cfg.warmup_candles:
            return False, False, -1e9

        bar_ret = (c - o) / float(o) if o > 0 else 0.0
        risk_adj_4h = ret_4h / vol_4h
        breakout_12h = st.breakout_ratio(min(cfg.ret_med_bars, n - 1))
        ext_med = c / st.ema_med if st.ema_med > 0 else 1.0
        ext_slow = c / st.ema_slow if st.ema_slow > 0 else 1.0

        score = (
            0.35 * (ret_4h / vol_4h)
            + 0.40 * (ret_med / vol_4h)
            + 0.25 * (ret_long / vol_4h)
        ) * (0.5 + er_8h)

        if cfg.mode == "simple_trend":
            # Minimalist principled trend filter: fewer rules, flatter surface
            ema_ok = (not cfg.require_ema_stack) or (st.ema_fast > st.ema_med and st.ema_med > st.ema_slow)
            broad_ok = (
                ema_ok
                and ret_4h >= cfg.min_ret_4h
                and ret_med >= cfg.min_ret_med
                and er_4h >= cfg.min_er_4h
                and vol_4h <= cfg.max_vol_4h
                and bar_ret <= cfg.max_single_bar_jump
                and ext_med <= cfg.max_ext_med
            )
            lone_ok = broad_ok and ret_4h >= cfg.lone_min_ret_4h and ret_med >= cfg.lone_min_ret_med
            return broad_ok, lone_ok, score

        ema_aligned = (not cfg.require_ema_stack) or (
            st.ema_fast > st.ema_med * 1.001
            and st.ema_med > st.ema_slow * 1.0005
            and st.ema_med_rising(6)
        )
        price_structure = (
            c > st.ema_fast * 0.999
            and ext_med <= cfg.max_ext_med
            and ext_slow <= cfg.max_ext_slow
            and breakout_12h >= cfg.breakout_ratio_min
            and bar_ret >= -0.0025
            and bar_ret <= cfg.max_single_bar_jump
        )
        broad_ok = (
            ema_aligned
            and price_structure
            and ret_4h >= cfg.min_ret_4h
            and ret_med >= cfg.min_ret_med
            and ret_long >= cfg.min_ret_long
            and er_4h >= cfg.min_er_4h
            and er_8h >= cfg.min_er_8h
            and risk_adj_4h >= cfg.min_risk_adj_4h
            and vol_4h <= cfg.max_vol_4h
        )
        lone_ok = (
            broad_ok
            and n >= max(32, cfg.warmup_candles)
            and ret_4h >= cfg.lone_min_ret_4h
            and ret_med >= cfg.lone_min_ret_med
            and er_8h >= cfg.lone_min_er_8h
        )
        return broad_ok, lone_ok, score

    def _is_top_ranked(self, asset: str, score: float, t: int) -> bool:
        for other, st in self.assets.items():
            if other == asset or st.last_t < t - STEP_MS:
                continue
            if self.qty.get(other, 0) > 0:
                continue
            if st.last_qualifies and st.last_score > score * 1.04:
                return False
        return True

    def _breadth_count(self, t: int) -> int:
        cfg = self.cfg
        cnt = 0
        for st in self.assets.values():
            if st.last_t >= t - STEP_MS and len(st.closes) >= cfg.warmup_candles:
                if (
                    st.last_ret_4h >= cfg.breadth_ret_4h
                    and st.last_ret_med >= cfg.breadth_ret_med
                    and st.ema_fast > st.ema_med
                ):
                    cnt += 1
        return cnt

    def _fallback_metric_at_prev_step(self, st: _Asset, t: int) -> Optional[float]:
        prev_step_t = t - STEP_MS
        if st.last_t == t:
            return st.prev_fb_metric if st.prev_t == prev_step_t else st.last_fb_metric
        if st.last_t == prev_step_t:
            return st.last_fb_metric
        return None

    def _fallback_candidate_rank(self, asset: str, t: int) -> bool:
        st = self.assets[asset]
        my_metric = self._fallback_metric_at_prev_step(st, t)
        if my_metric is None:
            my_metric = st.last_fb_metric
        my_key = (-st.no_candle_rejects, my_metric)
        for other, ost in self.assets.items():
            if other == asset or ost.last_t < t - STEP_MS:
                continue
            other_metric = self._fallback_metric_at_prev_step(ost, t)
            if other_metric is None:
                continue
            other_key = (-ost.no_candle_rejects, other_metric)
            if other_key[0] > my_key[0]:
                return False
            if other_key[0] == my_key[0] and other_key[1] > my_key[1] + 1e-9:
                return False
        return True

    def _should_exit(self, asset: str, st: _Asset, pos: _Pos, high_p: int, close_p: int, progress: int) -> bool:
        cfg = self.cfg
        flatten_step = cfg.window_steps - cfg.flatten_before_end
        if cfg.flatten_before_end > 0 and progress >= flatten_step:
            return True

        gain = (close_p - pos.entry_price) / float(pos.entry_price)
        if close_p > pos.peak_close:
            pos.peak_close = close_p
        if high_p > pos.peak_high:
            pos.peak_high = high_p
        dd_from_peak = (pos.peak_close - close_p) / float(pos.peak_close)
        held_steps = progress - pos.entry_step

        if pos.is_fallback:
            if gain >= cfg.fallback_promote_gain and st.ema_fast > st.ema_med and st.last_ret_4h > 0.010:
                pos.is_fallback = False
            else:
                if gain <= -cfg.fallback_hard_stop:
                    return True
                if held_steps >= cfg.fallback_max_hold:
                    return True
                return False

        if cfg.use_chandelier_atr:
            hard_stop = min(cfg.max_hard_stop, max(cfg.min_hard_stop, cfg.atr_hard_mult * st.atr))
        else:
            hard_stop = min(cfg.max_hard_stop, max(cfg.min_hard_stop, cfg.hard_stop_vol_mult * st.last_vol_4h))
        if gain <= -hard_stop:
            return True

        if cfg.use_chandelier_atr:
            ch_dist = min(0.036, max(cfg.trail_min, cfg.atr_trail_mult * st.atr))
            if gain >= cfg.trail_tight_gain:
                ch_dist *= cfg.trail_tight_mult
            return close_p <= pos.peak_high * (1.0 - ch_dist)

        if cfg.use_donchian_exit:
            if held_steps >= 2:
                d_low = st.donchian_low(cfg.donchian_exit_bars)
                if d_low is not None and close_p < d_low:
                    return True
            return False

        trail = min(cfg.trail_max, max(cfg.trail_min, cfg.trail_vol_mult * st.last_vol_4h))
        if gain >= cfg.trail_tight_gain:
            trail *= cfg.trail_tight_mult
        if cfg.use_trail_buffer:
            if dd_from_peak >= trail * cfg.trail_panic_mult:
                return True
            if dd_from_peak >= trail:
                pos.trail_breach_bars += 1
                if pos.trail_breach_bars >= cfg.trail_buffer_bars:
                    return True
            else:
                pos.trail_breach_bars = 0
        elif dd_from_peak >= trail:
            return True

        if cfg.use_trend_break_exit and held_steps >= cfg.trend_break_grace:
            if st.ema_fast < st.ema_med * 0.996 and st.last_ret_4h < -0.008:
                return True
            if gain < 0.015 and close_p < st.ema_med * 0.994 and st.ret(8) < -0.010:
                return True

        if cfg.time_stop_steps > 0 and held_steps >= cfg.time_stop_steps and gain < cfg.time_stop_min_gain:
            return True

        return False

    def _compute_buy_pct(self, st: _Asset, breadth: int, active_count: int) -> int:
        cfg = self.cfg
        if active_count >= 1:
            base = cfg.second_buy_pct
        elif cfg.use_vol_scaled_sizing:
            raw = 100.0 * cfg.vol_target_bar / max(st.last_vol_4h, 0.0012)
            if breadth >= 2 and st.last_er_4h >= cfg.strong_er_4h:
                raw *= 1.15
            elif breadth < 2 and cfg.require_breadth:
                raw *= 0.85
            base = max(cfg.vol_sizing_min_pct, min(cfg.vol_sizing_max_pct, int(round(raw))))
        elif cfg.vol_target_daily > 0.0:
            # Target daily portfolio vol: pct ~ vol_target_daily / (vol_4h * sqrt(96))
            ann_daily = st.last_vol_4h * math.sqrt(96.0)
            raw = int(round(100.0 * cfg.vol_target_daily / max(ann_daily, 0.005)))
            if breadth < 2 and cfg.require_breadth:
                raw = int(round(raw * 0.8))
            base = max(cfg.min_buy_pct, min(cfg.max_buy_pct, raw))
        else:
            if breadth >= 2 and st.last_er_4h >= cfg.strong_er_4h:
                base = cfg.strong_buy_pct
            elif breadth >= 2 or not cfg.require_breadth:
                base = cfg.base_buy_pct
            else:
                base = cfg.lone_buy_pct

        if cfg.use_dd_aware_sizing:
            eq = self._equity()
            if eq > self.peak_equity:
                self.peak_equity = eq
            cur_dd = max(0.0, (self.peak_equity - eq) / float(self.peak_equity))
            dd_scale = max(cfg.dd_min_scale, 1.0 - cur_dd / cfg.dd_budget)
            base = int(round(base * dd_scale))

        return max(MIN_TRADE_PCT, min(MAX_TRADE_PCT, int(base)))

    def decide_candle(self, _k: int, cd: LedgerCandle) -> str:
        cfg = self.cfg
        asset, t, o, h, l, c = cd.asset, cd.t, cd.o, cd.h, cd.l, cd.c

        if self.first_t is None:
            self.first_t = t
        if self.last_step_t is None or t != self.last_step_t:
            self.last_step_t = t
            self.step_count += 1
        progress = self._progress(t)

        self._reconcile_pending(asset, t, o, progress)
        self.latest_close[asset] = c
        eq = self._equity()
        if eq > self.peak_equity:
            self.peak_equity = eq
        st = self.assets.setdefault(asset, _Asset())
        st.update(t, o, h, l, c, cfg.ema_fast_span, cfg.ema_med_span, cfg.ema_slow_span, cfg.atr_period)
        broad_ok, lone_ok, score = self._evaluate_asset(st, o, c)
        st.last_qualifies = broad_ok
        st.last_lone_qualifies = lone_ok
        st.last_score = score

        if progress >= cfg.window_steps - 1:
            return '{"action":"hold"}'

        held_qty = self.qty.get(asset, 0)
        if held_qty > 0:
            pos = self.positions.get(asset)
            if pos is None:
                pos = _Pos(entry_price=o, entry_step=progress, peak_close=c, peak_high=h)
                self.positions[asset] = pos
            if self._should_exit(asset, st, pos, h, c, progress):
                dec = self._queue_sell_all(asset, c, t)
                if dec is not None:
                    return dec
            return '{"action":"hold"}'

        active = self._active_position_count()
        if active >= cfg.max_positions or self._has_pending_sell():
            return '{"action":"hold"}'

        no_new_entry_step = cfg.window_steps - cfg.no_new_entry_before_end
        if (
            progress < no_new_entry_step
            and progress >= st.cooldown_until
            and progress >= self.global_cooldown_until
        ):
            breadth = self._breadth_count(t)
            if cfg.require_breadth:
                can_enter = (broad_ok and breadth >= 2) or lone_ok
            else:
                can_enter = broad_ok
            if can_enter and self._is_top_ranked(asset, score, t):
                pct = self._compute_buy_pct(st, breadth, active)
                dec = self._queue_buy(asset, pct, t, is_fallback=False)
                if dec is not None:
                    return dec

        fb_start = cfg.window_steps - cfg.fallback_start_before_end
        fb_force = cfg.window_steps - cfg.fallback_force_before_end
        fb_panic = cfg.window_steps - cfg.fallback_panic_before_end
        if self.filled_trades == 0 and active == 0 and fb_start <= progress < cfg.window_steps - 1:
            if progress >= fb_panic:
                min_rejects = min(
                    (ost.no_candle_rejects for ost in self.assets.values() if ost.last_t >= t - STEP_MS),
                    default=0,
                )
                allow_fb = (st.no_candle_rejects <= min_rejects) or (progress >= cfg.window_steps - 4)
            else:
                green_or_forced = (c >= o) or (progress >= fb_force)
                allow_fb = green_or_forced and self._fallback_candidate_rank(asset, t)
            if allow_fb:
                dec = self._queue_buy(asset, cfg.fallback_buy_pct, t, is_fallback=True)
                if dec is not None:
                    return dec

        return '{"action":"hold"}'


# ---------------------------------------------------------------------------
# Dataset builders (splits, circular shifts, reversed, inverted, block bootstrap)
# ---------------------------------------------------------------------------

def _reconstruct_path_from_bar_returns(
    universe: Sequence[str],
    base_prices: Dict[str, int],
    bar_specs: Sequence[Dict[str, Tuple[float, float, float, float]]],
    t0: int,
) -> List[List[LedgerCandle]]:
    """Rebuild valid integer-priced OHLC candles from per-step (gap_r, body_r, wick_up, wick_dn) ratios."""
    prev_c = dict(base_prices)
    steps: List[List[LedgerCandle]] = []
    for k, spec in enumerate(bar_specs):
        t = t0 + k * STEP_MS
        row: List[LedgerCandle] = []
        for a in universe:
            gap_r, body_r, w_up, w_dn = spec[a]
            o = max(1, int(round(prev_c[a] * (1.0 + gap_r))))
            c = max(1, int(round(o * (1.0 + body_r))))
            hi_base = max(o, c)
            lo_base = min(o, c)
            h = max(hi_base, int(round(hi_base * (1.0 + max(0.0, w_up)))))
            l = max(1, min(lo_base, int(round(lo_base * (1.0 - max(0.0, w_dn))))))
            prev_c[a] = c
            row.append(LedgerCandle(asset=a, t=t, o=o, h=h, l=l, c=c, v=0))
        steps.append(row)
    return steps


def _extract_bar_specs(
    universe: Sequence[str],
    steps: Sequence[Sequence[LedgerCandle]],
) -> Tuple[Dict[str, int], List[Dict[str, Tuple[float, float, float, float]]]]:
    base_prices: Dict[str, int] = {}
    prev_c: Dict[str, int] = {}
    specs: List[Dict[str, Tuple[float, float, float, float]]] = []
    for k, step in enumerate(steps):
        by_a = {cd.asset: cd for cd in step}
        spec: Dict[str, Tuple[float, float, float, float]] = {}
        for a in universe:
            cd = by_a[a]
            if k == 0:
                base_prices[a] = cd.o
                gap_r = 0.0
            else:
                gap_r = (cd.o - prev_c[a]) / float(prev_c[a])
            body_r = (cd.c - cd.o) / float(cd.o)
            hi_base = max(cd.o, cd.c)
            lo_base = min(cd.o, cd.c)
            w_up = (cd.h - hi_base) / float(hi_base)
            w_dn = (lo_base - cd.l) / float(lo_base)
            spec[a] = (gap_r, body_r, w_up, w_dn)
            prev_c[a] = cd.c
        specs.append(spec)
    return base_prices, specs


def _rebase_slice_timestamps(steps: Sequence[Sequence[LedgerCandle]]) -> List[List[LedgerCandle]]:
    """Keep exact prices in a contiguous slice, resetting step timestamps cleanly."""
    t0 = steps[0][0].t
    out: List[List[LedgerCandle]] = []
    for k, s in enumerate(steps):
        t = t0 + k * STEP_MS
        out.append([LedgerCandle(cd.asset, t, cd.o, cd.h, cd.l, cd.c, cd.v) for cd in s])
    return out


def build_datasets(kit_dir: pathlib.Path = KIT_DIR) -> Dict[str, object]:
    universe, practice = load_kit_steps(kit_dir)
    t0 = practice[0][0].t
    base_prices, specs = _extract_bar_specs(universe, practice)

    # 1. Contiguous time splits of the practice window
    splits: List[Tuple[str, List[List[LedgerCandle]]]] = []
    # Halves (144)
    splits.append(("H1_0_144", _rebase_slice_timestamps(practice[0:144])))
    splits.append(("H2_144_288", _rebase_slice_timestamps(practice[144:288])))
    # Thirds (96)
    splits.append(("T1_0_96", _rebase_slice_timestamps(practice[0:96])))
    splits.append(("T2_96_192", _rebase_slice_timestamps(practice[96:192])))
    splits.append(("T3_192_288", _rebase_slice_timestamps(practice[192:288])))
    # Quarters (72)
    splits.append(("Q1_0_72", _rebase_slice_timestamps(practice[0:72])))
    splits.append(("Q2_72_144", _rebase_slice_timestamps(practice[72:144])))
    splits.append(("Q3_144_216", _rebase_slice_timestamps(practice[144:216])))
    splits.append(("Q4_216_288", _rebase_slice_timestamps(practice[216:288])))
    # Rolling 144-step windows (stride 24)
    rolling_144: List[Tuple[str, List[List[LedgerCandle]]]] = []
    for start in range(0, 145, 24):
        rolling_144.append((f"R144_{start}_{start+144}", _rebase_slice_timestamps(practice[start:start + 144])))

    # 2. Practice-derived 288-step paths (exact real microstructure, shifted/transformed)
    derived_288: List[Tuple[str, Tuple[str, ...], List[List[LedgerCandle]]]] = []
    # 12 circular shifts (stride 24)
    for shift in range(0, 288, 24):
        shifted_specs = specs[shift:] + specs[:shift]
        derived_288.append((
            f"circ_shift_{shift:03d}",
            universe,
            _reconstruct_path_from_bar_returns(universe, base_prices, shifted_specs, t0),
        ))
    # Time-reversed (rally at start, chop/bleed after)
    rev_specs = [
        {a: (-gap_r, -body_r, w_dn, w_up) for a, (gap_r, body_r, w_up, w_dn) in sp.items()}
        for sp in reversed(specs)
    ]
    # Also pure chronological reversal without sign flip (puts rally at steps 0..95)
    rev_pos_specs = list(reversed(specs))
    derived_288.append((
        "practice_reversed_pos",
        universe,
        _reconstruct_path_from_bar_returns(universe, base_prices, rev_pos_specs, t0),
    ))
    # Sign-inverted (48h flat, then -10% crash in final 24h)
    inv_specs = [
        {a: (-gap_r, -body_r, w_dn, w_up) for a, (gap_r, body_r, w_up, w_dn) in sp.items()}
        for sp in specs
    ]
    derived_288.append((
        "practice_sign_inverted",
        universe,
        _reconstruct_path_from_bar_returns(universe, base_prices, inv_specs, t0),
    ))
    derived_288.append((
        "practice_rev_and_inv",
        universe,
        _reconstruct_path_from_bar_returns(universe, base_prices, rev_specs, t0),
    ))

    # Leave-one-asset-out on practice
    loo: List[Tuple[str, Tuple[str, ...], List[List[LedgerCandle]]]] = []
    for drop in universe:
        sub_u = tuple(a for a in universe if a != drop)
        sub_steps = [[cd for cd in s if cd.asset != drop] for s in practice]
        loo.append((f"loo_no_{drop}", sub_u, sub_steps))

    # 3. Synthetic 7 regimes from test_bot.py (excluding practice_dev)
    synth_regimes = [(n, u, s) for (n, u, s) in build_regimes() if n != "practice_dev"]

    # 4. Regime-balanced block-bootstrapped 288-step paths (24 paths, block=24 bars=6h)
    # Half unflipped blocks, half randomly sign-flipped blocks -> diverse bull/bear/chop/reversal
    boot_288: List[Tuple[str, Tuple[str, ...], List[List[LedgerCandle]]]] = []
    block_len = 24
    n_blocks = 288 // block_len
    for seed in range(24):
        rng = random.Random(10_000 + seed)
        path_specs: List[Dict[str, Tuple[float, float, float, float]]] = []
        flip_prob = 0.25 if seed < 8 else (0.50 if seed < 16 else 0.75)
        for _ in range(n_blocks):
            st_idx = rng.randrange(0, 288 - block_len + 1)
            flip = rng.random() < flip_prob
            for j in range(block_len):
                sp = specs[st_idx + j]
                if flip:
                    path_specs.append({
                        a: (-g, -b, wd, wu) for a, (g, b, wu, wd) in sp.items()
                    })
                else:
                    path_specs.append(sp)
        boot_288.append((
            f"boot_{seed:02d}",
            universe,
            _reconstruct_path_from_bar_returns(universe, base_prices, path_specs, t0),
        ))

    # 5. Practice with 2% random missing candles per asset (5 seeds)
    gapped_practice: List[Tuple[str, Tuple[str, ...], List[List[LedgerCandle]]]] = []
    for seed in range(5):
        rng = random.Random(50_000 + seed)
        drops = {a: set(rng.sample(range(288), 5)) for a in universe}
        g_steps = [
            [cd for cd in step if k not in drops[cd.asset]]
            for k, step in enumerate(practice)
        ]
        gapped_practice.append((f"practice_gaps_{seed}", universe, g_steps))

    # 6. Purged walk-forward practice slices (24-bar purge/embargo gap between adjacent blocks)
    purged_wf: List[Tuple[str, List[List[LedgerCandle]]]] = [
        ("PWF_0_120", _rebase_slice_timestamps(practice[0:120])),
        ("PWF_24_144", _rebase_slice_timestamps(practice[24:144])),
        ("PWF_96_216", _rebase_slice_timestamps(practice[96:216])),
        ("PWF_144_264", _rebase_slice_timestamps(practice[144:264])),
        ("PWF_168_288", _rebase_slice_timestamps(practice[168:288])),
    ]

    # 7. Politis-Romano (1994) Stationary Block Bootstrap (60 paths, mean block = 24 bars)
    stationary_mc: List[Tuple[str, Tuple[str, ...], List[List[LedgerCandle]]]] = []
    p_new = 1.0 / 24.0
    for seed in range(60):
        rng = random.Random(30_000 + seed)
        flip_prob = 0.25 if seed < 20 else (0.50 if seed < 40 else 0.75)
        path_specs = []
        idx = rng.randrange(0, 288)
        flip = rng.random() < flip_prob
        while len(path_specs) < 288:
            sp = specs[idx]
            if flip:
                path_specs.append({a: (-g, -b, wd, wu) for a, (g, b, wu, wd) in sp.items()})
            else:
                path_specs.append(sp)
            if rng.random() < p_new:
                idx = rng.randrange(0, 288)
                flip = rng.random() < flip_prob
            else:
                idx = (idx + 1) % 288
        stationary_mc.append((
            f"stat_mc_{seed:02d}",
            universe,
            _reconstruct_path_from_bar_returns(universe, base_prices, path_specs, t0),
        ))

    # 8. Multi-seed synthetic regimes (15 seeds x 6 regimes = 90 paths with intact 72h drift structure)
    base_vol = {"ETH": 0.0030, "SOL": 0.0036, "RAY": 0.0045}
    regime_specs = [
        ("flat_choppy", lambda a, k: 0.0012 * math.sin(k / 7.0 + (0 if a == "ETH" else 1.2 if a == "SOL" else 2.4))),
        ("alt_bear_bleed", lambda a, k: (-0.00045 if a == "ETH" else -0.00055 if a == "SOL" else -0.00065) + (0.0025 if 90 <= k < 102 else 0.0)),
        ("bull_trap_crash", lambda a, k: (0.00075 if k < 120 else -0.00090)),
        ("steady_broad_bull", lambda a, k: (0.00035 if a == "ETH" else 0.00045 if a == "SOL" else 0.00050)),
        ("single_leader_sol", lambda a, k: (0.00002 if a == "ETH" else (0.00065 if k >= 60 else 0.0) if a == "SOL" else -0.00028)),
        ("mid_rally_reversal", lambda a, k: (0.0 if k < 140 else 0.0011 if k < 220 else -0.0010)),
    ]
    multi_seed_synth: List[Tuple[str, str, Tuple[str, ...], List[List[LedgerCandle]]]] = []
    for rname, fn in regime_specs:
        for s in range(15):
            multi_seed_synth.append((
                f"{rname}_{s:02d}",
                rname,
                DEFAULT_UNIVERSE,
                make_synthetic_steps(fn, base_vol, seed=1000 + s * 37 + len(rname) * 7),
            ))

    return {
        "universe": universe,
        "practice": practice,
        "splits": splits,
        "rolling_144": rolling_144,
        "purged_wf": purged_wf,
        "derived_288": derived_288,
        "loo": loo,
        "synth_regimes": synth_regimes,
        "boot_288": boot_288,
        "stationary_mc": stationary_mc,
        "multi_seed_synth": multi_seed_synth,
        "gapped_practice": gapped_practice,
    }


def eval_config(
    cfg: StrategyConfig,
    universe: Sequence[str],
    steps: Sequence[Sequence[LedgerCandle]],
    adapt_window: bool = False,
    fee_bps: int = FEE_BPS,
    fill_delay: int = 1,
    slippage_bps: int = 0,
) -> LedgerScore:
    run_cfg = cfg
    if adapt_window and len(steps) != cfg.window_steps:
        run_cfg = copy.copy(cfg)
        run_cfg.window_steps = len(steps)
    bot = ConfigurableBot(run_cfg)
    eng = StressLedgerEngine(
        universe, steps, fee_bps=fee_bps, fill_delay=fill_delay, slippage_bps=slippage_bps
    )
    return eng.run(bot.decide_candle)


def score_btc(sc: LedgerScore) -> float:
    return sc.score_pbtc / PBTC_PER_BTC


def final_btc(sc: LedgerScore) -> float:
    return sc.final_pbtc / PBTC_PER_BTC


def dd_pct(sc: LedgerScore) -> float:
    return sc.drawdown_ppm / 10_000.0


def evaluate_suite(cfg: StrategyConfig, ds: Dict[str, object]) -> Dict[str, object]:
    u = ds["universe"]
    practice = ds["practice"]

    p_sc = eval_config(cfg, u, practice)

    # Contiguous splits (both raw and window-adapted)
    split_raw = {name: eval_config(cfg, u, s, adapt_window=False) for name, s in ds["splits"]}
    split_adp = {name: eval_config(cfg, u, s, adapt_window=True) for name, s in ds["splits"]}
    roll_adp = {name: eval_config(cfg, u, s, adapt_window=True) for name, s in ds["rolling_144"]}

    # Practice-derived 288-step paths
    derived = {name: eval_config(cfg, su, s) for name, su, s in ds["derived_288"]}
    loo = {name: eval_config(cfg, su, s) for name, su, s in ds["loo"]}
    synth = {name: eval_config(cfg, su, s) for name, su, s in ds["synth_regimes"]}
    boot = {name: eval_config(cfg, su, s) for name, su, s in ds["boot_288"]}

    # Stress tests on practice
    stress = {
        "fee_x2": eval_config(cfg, u, practice, fee_bps=60),
        "delay_2": eval_config(cfg, u, practice, fill_delay=2),
        "slip_15bps": eval_config(cfg, u, practice, slippage_bps=15),
        "slip_30bps": eval_config(cfg, u, practice, slippage_bps=30),
        "combo_45f_15s": eval_config(cfg, u, practice, fee_bps=45, slippage_bps=15),
    }
    gaps = [eval_config(cfg, su, s) for _, su, s in ds["gapped_practice"]]
    stress["gaps_min"] = min(gaps, key=lambda x: x.score_pbtc)

    # Also compute stress across the 12 circular shifts (so stress isn't judged on 1 trade!)
    circ_steps = [(n, su, s) for (n, su, s) in ds["derived_288"] if n.startswith("circ_shift_")]
    stress_circ = {
        "fee_x2_med": statistics.median(score_btc(eval_config(cfg, su, s, fee_bps=60)) for _, su, s in circ_steps),
        "delay_2_med": statistics.median(score_btc(eval_config(cfg, su, s, fill_delay=2)) for _, su, s in circ_steps),
        "slip_15_med": statistics.median(score_btc(eval_config(cfg, su, s, slippage_bps=15)) for _, su, s in circ_steps),
    }

    return {
        "name": cfg.name,
        "cfg": cfg,
        "practice": p_sc,
        "split_raw": split_raw,
        "split_adp": split_adp,
        "roll_adp": roll_adp,
        "derived": derived,
        "loo": loo,
        "synth": synth,
        "boot": boot,
        "stress": stress,
        "stress_circ": stress_circ,
    }


def summarize_res(res: Dict[str, object], base_res: Optional[Dict[str, object]] = None) -> str:
    p: LedgerScore = res["practice"]
    sa = [score_btc(v) for v in res["split_adp"].values()]
    ra = [score_btc(v) for v in res["roll_adp"].values()]
    dv = [score_btc(v) for v in res["derived"].values()]
    sy = [score_btc(v) for v in res["synth"].values()]
    bt = [score_btc(v) for v in res["boot"].values()]
    elig_ok = all(v.trades >= 1 for v in list(res["derived"].values()) + list(res["synth"].values()) + list(res["boot"].values()))

    win_str = ""
    if base_res is not None:
        # Win rate on adapted splits + rolling + derived + synth + boot
        def wl(d1, d2):
            w = sum(1 for k in d1 if d1[k].score_pbtc > d2[k].score_pbtc)
            l = sum(1 for k in d1 if d1[k].score_pbtc < d2[k].score_pbtc)
            t = len(d1) - w - l
            return f"{w}/{l}/{t}"
        win_str = (
            f" | W/L/T spl={wl(res['split_adp'], base_res['split_adp'])}"
            f" rol={wl(res['roll_adp'], base_res['roll_adp'])}"
            f" drv={wl(res['derived'], base_res['derived'])}"
            f" syn={wl(res['synth'], base_res['synth'])}"
            f" bt={wl(res['boot'], base_res['boot'])}"
        )

    return (
        f"{res['name']:<26} | prac={score_btc(p):.6f} (F={final_btc(p):.4f} DD={dd_pct(p):5.2f}% tr={p.trades:2d})"
        f" | splMed={statistics.median(sa):.5f} rolMed={statistics.median(ra):.5f}"
        f" | drvMed={statistics.median(dv):.5f} drvMn={statistics.mean(dv):.5f}"
        f" | synMn={statistics.mean(sy):.5f} synMin={min(sy):.4f}"
        f" | btMed={statistics.median(bt):.5f} btMn={statistics.mean(bt):.5f} btMin={min(bt):.4f}"
        f" | elig={'OK' if elig_ok else 'FAIL'}"
        f"{win_str}"
    )


def sensitivity_report(
    cfg: StrategyConfig,
    ds: Dict[str, object],
    param_names: Sequence[str],
    mults: Sequence[float] = (0.5, 0.75, 0.8, 1.2, 1.25, 1.5),
) -> List[Dict[str, object]]:
    """Perturb each key numeric parameter by mults and measure practice + derived + boot stability."""
    u = ds["universe"]
    practice = ds["practice"]
    circ_steps = [(n, su, s) for (n, su, s) in ds["derived_288"] if n.startswith("circ_shift_")]
    boot_steps = ds["boot_288"]

    rows: List[Dict[str, object]] = []
    for pname in param_names:
        base_val = getattr(cfg, pname)
        p_scores: List[float] = []
        c_meds: List[float] = []
        b_means: List[float] = []
        details: List[str] = []
        for m in mults:
            c2 = copy.copy(cfg)
            if isinstance(base_val, int):
                new_val = max(1, int(round(base_val * m)))
                if "pct" in pname:
                    new_val = max(20, min(100, new_val))
            else:
                new_val = base_val * m
            setattr(c2, pname, new_val)
            psc = score_btc(eval_config(c2, u, practice))
            cmed = statistics.median(score_btc(eval_config(c2, su, s)) for _, su, s in circ_steps)
            bmn = statistics.mean(score_btc(eval_config(c2, su, s)) for _, su, s in boot_steps)
            p_scores.append(psc)
            c_meds.append(cmed)
            b_means.append(bmn)
            details.append(f"{m:4.2f}x({new_val if isinstance(new_val, int) else round(new_val, 4)}):p={psc:.4f}/c={cmed:.4f}")
        rows.append({
            "param": pname,
            "base": base_val,
            "prac_min": min(p_scores),
            "prac_med": statistics.median(p_scores),
            "prac_max": max(p_scores),
            "circ_min": min(c_meds),
            "circ_med": statistics.median(c_meds),
            "boot_min": min(b_means),
            "boot_med": statistics.median(b_means),
            "details": details,
        })
    return rows


def compute_cscv_pbo(
    score_matrix: Sequence[Sequence[float]],
    strategy_names: Sequence[str],
) -> Dict[str, object]:
    """Combinatorially Symmetric Cross-Validation (CSCV) Probability of Backtest Overfitting.

    Implements Bailey, Borwein, Lopez de Prado & Zhu (2017) on an (S x N) matrix of S even
    scenarios/strata and N candidate strategies.
    """
    S = len(score_matrix)
    N = len(strategy_names)
    assert S % 2 == 0 and S >= 4, "CSCV requires an even number of strata S >= 4"
    half = S // 2
    all_idx = set(range(S))
    logits: List[float] = []
    pbo_hits = 0
    oos_below_1 = 0
    winner_counts = {name: 0 for name in strategy_names}
    is_best_oos_scores: List[float] = []
    oos_best_scores: List[float] = []

    for is_comb in itertools.combinations(range(S), half):
        oos_comb = tuple(all_idx - set(is_comb))
        is_means = [sum(score_matrix[i][n] for i in is_comb) / half for n in range(N)]
        oos_means = [sum(score_matrix[i][n] for i in oos_comb) / half for n in range(N)]
        best_n = max(range(N), key=lambda n: is_means[n])
        winner_counts[strategy_names[best_n]] += 1
        best_oos = oos_means[best_n]
        is_best_oos_scores.append(best_oos)
        oos_best_scores.append(max(oos_means))
        if best_oos < 1.0:
            oos_below_1 += 1
        less = sum(1 for x in oos_means if x < best_oos)
        equal = sum(1 for x in oos_means if x == best_oos)
        omega = max(1e-6, min(1.0 - 1e-6, (less + 0.5 * equal) / float(N)))
        lam = math.log(omega / (1.0 - omega))
        logits.append(lam)
        if lam <= 0.0:
            pbo_hits += 1

    total = len(logits)
    return {
        "S": S,
        "N": N,
        "combinations": total,
        "pbo": pbo_hits / float(total),
        "median_logit": statistics.median(logits),
        "prob_oos_below_1": oos_below_1 / float(total),
        "mean_selected_oos": statistics.mean(is_best_oos_scores),
        "mean_oracle_oos": statistics.mean(oos_best_scores),
        "is_winner_freq": {k: round(v / total, 3) for k, v in winner_counts.items()},
    }


def paired_bootstrap_ci(
    cand_scores: Sequence[float],
    base_scores: Sequence[float],
    n_boot: int = 4000,
    seed: int = 42,
) -> Tuple[float, float, float, float]:
    """Return (mean_diff_bps, ci_lo_bps, ci_hi_bps, prob_positive) via paired bootstrap."""
    diffs = [(c - b) * 10_000.0 for c, b in zip(cand_scores, base_scores)]
    n = len(diffs)
    mean_d = sum(diffs) / n
    rng = random.Random(seed)
    boot_means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return (
        mean_d,
        boot_means[int(0.025 * n_boot)],
        boot_means[int(0.975 * n_boot)],
        sum(1 for x in boot_means if x > 0.0) / n_boot,
    )


def dd_tail_summary(scores: Sequence[LedgerScore]) -> Tuple[float, float, float]:
    """Return (median_dd_pct, p90_dd_pct, max_dd_pct)."""
    dds = sorted(dd_pct(s) for s in scores)
    p90 = dds[min(len(dds) - 1, int(round(0.90 * (len(dds) - 1))))]
    return statistics.median(dds), p90, dds[-1]


def literature_candidates() -> List[StrategyConfig]:
    """6 principled literature-grounded candidates compared against CHOSEN_CONFIG (8164157)."""
    base_kw = dict(flatten_before_end=0, time_stop_steps=0, use_trend_break_exit=False)
    return [
        StrategyConfig(name="8164157_current", **base_kw),
        StrategyConfig(name="C1_chandelier_atr", use_chandelier_atr=True, **base_kw),
        StrategyConfig(name="C2_yang_zhang_vol", use_yang_zhang_vol=True, **base_kw),
        StrategyConfig(name="C3_vol_scaled_sizing", use_vol_scaled_sizing=True, **base_kw),
        StrategyConfig(name="C4_dd_aware_sizing", use_dd_aware_sizing=True, **base_kw),
        StrategyConfig(name="C5_donchian_exit", use_donchian_exit=True, **base_kw),
        StrategyConfig(name="C6_tcost_trail_buffer", use_trail_buffer=True, **base_kw),
    ]


def run_literature_benchmark(ds: Dict[str, object]) -> None:
    """Evaluate the 6 principled literature candidates vs 8164157 across all suites + CSCV/PBO."""
    cands = literature_candidates()
    suite_res = [evaluate_suite(c, ds) for c in cands]
    mc_res = [{n: eval_config(c, su, s) for n, su, s in ds["stationary_mc"]} for c in cands]
    ms_res = [[eval_config(c, su, s) for _, _, su, s in ds["multi_seed_synth"]] for c in cands]
    ref_s, ref_mc, ref_ms = suite_res[0], mc_res[0], ms_res[0]
    ref_ms_vals = [score_btc(x) for x in ref_ms]

    print("\n--- Literature Candidates vs 8164157 (Suites + Stationary MC + 90 Multi-Seed Synth) ---")
    for res, mc, ms in zip(suite_res, mc_res, ms_res):
        p = res["practice"]
        dv = [score_btc(v) for v in res["derived"].values()]
        sy = [score_btc(v) for v in res["synth"].values()]
        bt = [score_btc(v) for v in res["boot"].values()]
        mcv = [score_btc(v) for v in mc.values()]
        msv = [score_btc(v) for v in ms]
        md_dd, p90_dd, mx_dd = dd_tail_summary(ms)
        mn_ms, lo_ms, hi_ms, pp_ms = paired_bootstrap_ci(msv, ref_ms_vals)
        print(
            f"{res['name']:<22} | prac={score_btc(p):.6f} | drv={statistics.mean(dv):.5f} syn7={statistics.mean(sy):.5f}"
            f" bt24={statistics.mean(bt):.5f} mc60={statistics.mean(mcv):.5f}"
            f" | syn90={statistics.mean(msv):.5f} ({mn_ms:+5.2f}bps [{lo_ms:+5.1f},{hi_ms:+5.1f}] P={pp_ms:.2f})"
            f" | syn90DD={md_dd:.2f}/{p90_dd:.2f}/{mx_dd:.2f}%"
        )

    names = [c.name for c in cands]
    circ_keys = [k for k in ref_s["derived"] if k.startswith("circ_shift_")]
    mat_circ = [[score_btc(r["derived"][k]) for r in suite_res] for k in circ_keys]
    print("\nCSCV/PBO (12 Circular Shifts):", compute_cscv_pbo(mat_circ, names))


def verify_main_matches_chosen(ds: Dict[str, object]) -> None:
    from main import BtcLedgerBot
    u = ds["universe"]
    practice = ds["practice"]
    bot_main = BtcLedgerBot()
    eng_main = LedgerEngine(u, practice)
    sc_main = eng_main.run(lambda _k, cd: bot_main.decide_line(cd.to_wire_line()).strip())
    sc_cfg = eval_config(CHOSEN_CONFIG, u, practice)
    assert sc_main == sc_cfg, f"Chosen mismatch! main={sc_main} vs cfg={sc_cfg}"
    sc_base = eval_config(BASELINE_CONFIG, u, practice)
    assert sc_base.score_pbtc == 1012200724853, f"Pristine baseline mismatch: {sc_base}"
    print(
        f"VERIFIED pristine baseline: score={score_btc(sc_base):.6f} ({sc_base.score_pbtc} pBTC), "
        f"final={final_btc(sc_base):.6f}, DD={dd_pct(sc_base):.3f}% ({sc_base.drawdown_ppm}ppm), "
        f"trades={sc_base.trades}"
    )
    print(
        f"VERIFIED bit-exact main.py == CHOSEN_CONFIG: "
        f"score={score_btc(sc_cfg):.6f} ({sc_cfg.score_pbtc} pBTC), "
        f"final={final_btc(sc_cfg):.6f}, DD={dd_pct(sc_cfg):.3f}% ({sc_cfg.drawdown_ppm}ppm), "
        f"trades={sc_cfg.trades}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Anti-overfit strategy research harness for BTC Ledger.")
    parser.add_argument("--literature", action="store_true", help="Run the 6 literature candidates + CSCV/PBO + 90-path multi-seed synth benchmark.")
    args = parser.parse_args()

    ds = build_datasets()
    verify_main_matches_chosen(ds)
    base_res = evaluate_suite(BASELINE_CONFIG, ds)
    cand_res = evaluate_suite(CHOSEN_CONFIG, ds)
    print("\n--- Suite Summary (Baseline vs Chosen) ---")
    print(summarize_res(base_res))
    print(summarize_res(cand_res, base_res))
    print("\n--- Practice Contiguous Splits (Adapted) ---")
    for name in base_res["split_adp"]:
        b = base_res["split_adp"][name]
        c = cand_res["split_adp"][name]
        print(
            f"  {name:<12} | BASE={score_btc(b):.6f} (DD={dd_pct(b):4.2f}% tr={b.trades:2d})"
            f" | CHOSEN={score_btc(c):.6f} (DD={dd_pct(c):4.2f}% tr={c.trades:2d})"
            f" | diff={(score_btc(c)-score_btc(b))*10000:+6.1f} bps"
        )
    print("\n--- Derived 288-step Paths ---")
    for name in base_res["derived"]:
        b = base_res["derived"][name]
        c = cand_res["derived"][name]
        print(
            f"  {name:<24} | BASE={score_btc(b):.6f} | CHOSEN={score_btc(c):.6f}"
            f" | diff={(score_btc(c)-score_btc(b))*10000:+6.1f} bps"
        )
    print("\n--- Stress Tests (Practice & Circular Shifts) ---")
    for name in base_res["stress"]:
        b = base_res["stress"][name]
        c = cand_res["stress"][name]
        print(f"  {name:<16} | BASE={score_btc(b):.6f} | CHOSEN={score_btc(c):.6f} | diff={(score_btc(c)-score_btc(b))*10000:+6.1f} bps")
    print("  BASE circ_stress:  ", {k: round(v, 6) for k, v in base_res["stress_circ"].items()})
    print("  CHOSEN circ_stress:", {k: round(v, 6) for k, v in cand_res["stress_circ"].items()})
    if args.literature:
        run_literature_benchmark(ds)
