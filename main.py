#!/usr/bin/env python3
"""BTC Ledger trading bot (agent-fun/btc-ledger/v1).

Strategy overview:
- Cash-first (BTC) defensive trend-following across ETH, SOL, RAY quoted in BTC.
- Multi-horizon momentum (4h, 12h, 24h) + rising EMA stack + Kaufman Efficiency
  Ratio + realized-volatility and overextension filters to avoid choppy noise
  and late blow-off chasing.
- Breadth-aware cross-asset relative-strength ranking: standard entries require
  broad altcoin-vs-BTC confirmation (>=2 assets constructive), while lone-asset
  breakouts require an elevated trend-quality bar. Holds at most one altcoin at
  a time, capping exposure (30%-40% of holdings) to bound worst drawdown since
  the competition score multiplies final BTC by (1 - worst drawdown).
- Asymmetric exit discipline: tight volatility-bounded hard stop and stall time
  stop for losers; wider volatility-scaled trailing stop and confirmed trend
  break for winners; asymmetric cooldown after losses; and pre-close flattening.
- Eligibility fallback: if no high-conviction trend fires before the late-window
  safety buffer, executes a single minimum-size (20%) tightly-stopped probe on
  the strongest asset so the >=1 filled-trade bar is met with minimal risk.

Protocol:
- Reads newline-delimited JSON candle lines from stdin until EOF.
- Writes exactly one JSON decision line to stdout per input line, flushed
  immediately. Deterministic, standard library only, no network, no randomness.
"""

from __future__ import annotations

import json
import math
import sys
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

# Exact protocol & ledger constants (matching agent-fun/btc-ledger/v1)
PBTC_PER_BTC = 10**12
QTY_PER_UNIT = 10**12
START_PBTC = PBTC_PER_BTC
BPS = 10_000
FEE_BPS = 30
STEP_MS = 15 * 60_000
HOLD_JSON = '{"action":"hold"}\n'

# Window & scheduling constants (288 steps of 15m = 72h)
WINDOW_STEPS = 288
WARMUP_CANDLES = 24          # 6h minimum history so 4h & medium horizons diverge
FLATTEN_STEP = 284           # Begin flattening 4 steps (1h) before final step 287
NO_NEW_ENTRY_STEP = 272      # Stop opening normal trend positions 4h before end
FALLBACK_START_STEP = 268    # Start eligibility fallback window (20 steps before end)
FALLBACK_FORCE_STEP = 275    # Force fallback even without green bar by this step
FALLBACK_PANIC_STEP = 280    # Unconditional fallback if still 0 filled trades

# Position sizing (% of total holdings, integer in [20, 100])
BASE_BUY_PCT = 35            # Standard high-conviction trend allocation
STRONG_BUY_PCT = 40          # Upgraded allocation when broad alt breakout confirms
LONE_BUY_PCT = 30            # More conservative allocation for single-asset outlier
FALLBACK_BUY_PCT = 20        # Minimum allowed size for eligibility fallback

# Entry thresholds (clearing 0.6% round-trip fee + drawdown penalty)
MIN_RET_4H = 0.014           # >= +1.4% over last 4h (16 candles)
MIN_RET_MED = 0.018          # >= +1.8% over medium horizon (up to 12h)
MIN_RET_LONG = 0.012         # >= +1.2% over long horizon (up to 24h)
MIN_ER_4H = 0.36             # Kaufman Efficiency Ratio over 4h
MIN_ER_8H = 0.28             # Kaufman Efficiency Ratio over 8h
MIN_RISK_ADJ_4H = 3.2        # ret_4h / vol_4h minimum signal-to-noise ratio
MAX_VOL_4H = 0.013           # Avoid erratic high-vol regimes
MAX_SINGLE_BAR_JUMP = 0.030  # Do not chase >3.0% single-candle spikes
MAX_EXT_MED = 1.045          # Avoid chasing >4.5% above 6h EMA
MAX_EXT_SLOW = 1.065         # Avoid chasing late overextended >6.5% above 14h EMA

# Stricter thresholds when only 1 of 3 assets is trending (idiosyncratic move)
LONE_MIN_RET_4H = 0.020
LONE_MIN_RET_MED = 0.030
LONE_MIN_ER_8H = 0.38

# Exit & risk controls
MIN_HARD_STOP = 0.016        # Minimum 1.6% hard stop from entry
MAX_HARD_STOP = 0.024        # Maximum 2.4% hard stop from entry
HARD_STOP_VOL_MULT = 4.5
TRAIL_MIN = 0.024            # Minimum 2.4% trailing stop (survives normal 15m pullbacks)
TRAIL_MAX = 0.034            # Cap trailing stop width at 3.4%
TRAIL_VOL_MULT = 6.5
TRAIL_TIGHT_GAIN = 0.065     # Tighten trailing stop once unrealized gain >= 6.5%
TRAIL_TIGHT_MULT = 0.80
TIME_STOP_STEPS = 24         # 6h stall limit if trade has not cleared fees
TIME_STOP_MIN_GAIN = 0.008   # Must be >= +0.8% after 6h
WIN_COOLDOWN_STEPS = 8       # 2h cooldown after a profitable exit
LOSS_COOLDOWN_STEPS = 16     # 4h cooldown after a losing exit (avoids chop whipsaw)

# Fallback probe risk controls
FALLBACK_HARD_STOP = 0.005   # Tight 0.5% stop for fallback probe
FALLBACK_MAX_HOLD = 2        # Exit after 2 steps (30m) unless clearly breaking out
FALLBACK_PROMOTE_GAIN = 0.015


def value_pbtc(qty: int, price: int) -> int:
    return (qty * price) // QTY_PER_UNIT


def after_fee(amount: int) -> int:
    return (amount * (BPS - FEE_BPS)) // BPS


@dataclass
class PendingOrder:
    asset: str
    side: str       # "buy" | "sell"
    amount: int     # spend pBTC for buy, qty for sell
    decided_t: int
    is_fallback: bool = False


@dataclass
class PositionInfo:
    entry_price: int
    entry_step: int
    peak_close: int
    is_fallback: bool = False


@dataclass
class AssetState:
    closes: Deque[int] = field(default_factory=lambda: deque(maxlen=120))
    opens: Deque[int] = field(default_factory=lambda: deque(maxlen=120))
    highs: Deque[int] = field(default_factory=lambda: deque(maxlen=120))
    lows: Deque[int] = field(default_factory=lambda: deque(maxlen=120))
    times: Deque[int] = field(default_factory=lambda: deque(maxlen=120))
    ema_med_hist: Deque[float] = field(default_factory=lambda: deque(maxlen=16))
    ema_fast: float = 0.0    # 8-bar (2h)
    ema_med: float = 0.0     # 24-bar (6h)
    ema_slow: float = 0.0    # 56-bar (14h)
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

    def update(self, t: int, o: int, h: int, l: int, c: int) -> None:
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
            self.ema_fast = (2.0 / 9.0) * cf + (7.0 / 9.0) * self.ema_fast
            self.ema_med = (2.0 / 25.0) * cf + (23.0 / 25.0) * self.ema_med
            self.ema_slow = (2.0 / 57.0) * cf + (55.0 / 57.0) * self.ema_slow
        self.ema_med_hist.append(self.ema_med)

    def ret(self, lookback: int) -> float:
        n = len(self.closes)
        if n < 2:
            return 0.0
        idx = max(0, n - 1 - lookback)
        base = self.closes[idx]
        if base <= 0:
            return 0.0
        return (self.closes[-1] - base) / float(base)

    def efficiency_ratio(self, lookback: int) -> float:
        n = len(self.closes)
        if n < 3:
            return 0.0
        start = max(0, n - 1 - lookback)
        net = abs(self.closes[-1] - self.closes[start])
        path = 0
        for i in range(start + 1, n):
            path += abs(self.closes[i] - self.closes[i - 1])
        if path <= 0:
            return 0.0
        return net / float(path)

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
        if hi <= 0:
            return 0.0
        return self.closes[-1] / float(hi)

    def ema_med_rising(self, bars: int = 6) -> bool:
        if len(self.ema_med_hist) <= bars:
            return self.ema_med > self.ema_slow
        return self.ema_med > self.ema_med_hist[-1 - bars] * 1.001


class BtcLedgerBot:
    def __init__(self) -> None:
        self.universe: List[str] = ["ETH", "SOL", "RAY"]
        self.assets: Dict[str, AssetState] = {}
        self.btc: int = START_PBTC
        self.qty: Dict[str, int] = {}
        self.latest_close: Dict[str, int] = {}
        self.pending: List[PendingOrder] = []
        self.positions: Dict[str, PositionInfo] = {}
        self.filled_trades: int = 0
        self.first_t: Optional[int] = None
        self.last_step_t: Optional[int] = None
        self.step_count: int = 0
        self.global_cooldown_until: int = -1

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

    def _reconcile_pending(self, asset: str, t: int, open_p: int, progress: int) -> None:
        """Mirror exact LedgerEngine next-open fills and no_candle rejections."""
        cur_rank = self._rank(asset)
        remaining: List[PendingOrder] = []
        for p in self.pending:
            expected_t = p.decided_t + STEP_MS
            if t > expected_t:
                self.assets.setdefault(p.asset, AssetState()).no_candle_rejects += 1
                continue
            if t < expected_t:
                remaining.append(p)
                continue
            if p.asset == asset:
                if p.side == "buy":
                    net_spend = after_fee(p.amount)
                    q = (net_spend * QTY_PER_UNIT) // open_p
                    if q > 0:
                        self.btc -= p.amount
                        self.qty[asset] = self.qty.get(asset, 0) + q
                        self.filled_trades += 1
                        self.positions[asset] = PositionInfo(
                            entry_price=open_p,
                            entry_step=progress,
                            peak_close=open_p,
                            is_fallback=p.is_fallback,
                        )
                else:
                    gross = value_pbtc(p.amount, open_p)
                    proceeds = after_fee(gross)
                    self.btc += proceeds
                    self.qty[asset] = max(0, self.qty.get(asset, 0) - p.amount)
                    self.filled_trades += 1
                    if self.qty[asset] == 0:
                        pos = self.positions.pop(asset, None)
                        st = self.assets.setdefault(asset, AssetState())
                        net_win = pos is not None and open_p > pos.entry_price * 1.007
                        cd = WIN_COOLDOWN_STEPS if net_win else LOSS_COOLDOWN_STEPS
                        st.cooldown_until = progress + cd
                        if not net_win and (pos is None or not pos.is_fallback):
                            self.global_cooldown_until = max(self.global_cooldown_until, progress + 8)
                continue
            if self._rank(p.asset) < cur_rank:
                self.assets.setdefault(p.asset, AssetState()).no_candle_rejects += 1
                continue
            remaining.append(p)
        self.pending = remaining

    def _queue_buy(self, asset: str, pct: int, t: int, is_fallback: bool = False) -> Optional[str]:
        eq = self._equity()
        want = (eq * pct) // 100
        waiting_buy = sum(p.amount for p in self.pending if p.side == "buy")
        if want <= 0 or want > self.btc - waiting_buy:
            return None
        self.pending.append(PendingOrder(asset=asset, side="buy", amount=want, decided_t=t, is_fallback=is_fallback))
        return f'{{"action":"buy","pct":{pct}}}\n'

    def _queue_sell_all(self, asset: str, close_p: int, t: int) -> Optional[str]:
        selling = sum(p.amount for p in self.pending if p.side == "sell" and p.asset == asset)
        left = self.qty.get(asset, 0) - selling
        if left <= 0:
            return None
        want = self._equity()  # pct = 100
        q = (want * QTY_PER_UNIT) // close_p
        if q == 0:
            return None
        sell_qty = left if q >= left else q
        self.pending.append(PendingOrder(asset=asset, side="sell", amount=sell_qty, decided_t=t))
        return '{"action":"sell","pct":100}\n'

    def _evaluate_asset(self, st: AssetState, o: int, c: int) -> Tuple[bool, bool, float]:
        """Compute broad-regime qualification, lone-asset qualification, and risk-adjusted score."""
        n = len(st.closes)
        ret_4h = st.ret(16)
        ret_med = st.ret(min(48, max(1, n - 1)))
        ret_long = st.ret(min(96, max(1, n - 1)))
        vol_4h = st.realized_vol(16)
        er_4h = st.efficiency_ratio(16)
        er_8h = st.efficiency_ratio(min(32, max(1, n - 1)))

        st.last_ret_4h = ret_4h
        st.last_ret_med = ret_med
        st.last_vol_4h = vol_4h
        st.last_er_4h = er_4h
        st.last_er_8h = er_8h
        st.last_fb_metric = st.ret(8) - 0.8 * vol_4h

        if n < WARMUP_CANDLES:
            return False, False, -1e9

        bar_ret = (c - o) / float(o) if o > 0 else 0.0
        risk_adj_4h = ret_4h / vol_4h
        breakout_12h = st.breakout_ratio(min(48, n - 1))
        ext_med = c / st.ema_med if st.ema_med > 0 else 1.0
        ext_slow = c / st.ema_slow if st.ema_slow > 0 else 1.0

        score = (
            0.35 * (ret_4h / vol_4h)
            + 0.40 * (ret_med / vol_4h)
            + 0.25 * (ret_long / vol_4h)
        ) * (0.5 + er_8h)

        ema_aligned = (
            st.ema_fast > st.ema_med * 1.001
            and st.ema_med > st.ema_slow * 1.0005
            and st.ema_med_rising(6)
        )
        price_structure = (
            c > st.ema_fast * 0.999
            and ext_med <= MAX_EXT_MED
            and ext_slow <= MAX_EXT_SLOW
            and breakout_12h >= 0.992
            and bar_ret >= -0.0025
            and bar_ret <= MAX_SINGLE_BAR_JUMP
        )

        broad_ok = (
            ema_aligned
            and price_structure
            and ret_4h >= MIN_RET_4H
            and ret_med >= MIN_RET_MED
            and ret_long >= MIN_RET_LONG
            and er_4h >= MIN_ER_4H
            and er_8h >= MIN_ER_8H
            and risk_adj_4h >= MIN_RISK_ADJ_4H
            and vol_4h <= MAX_VOL_4H
        )

        lone_ok = (
            broad_ok
            and n >= 32
            and ret_4h >= LONE_MIN_RET_4H
            and ret_med >= LONE_MIN_RET_MED
            and er_8h >= LONE_MIN_ER_8H
        )
        return broad_ok, lone_ok, score

    def _has_open_or_pending_position(self) -> bool:
        if any(q > 0 for q in self.qty.values()):
            return True
        if any(p.side in ("buy", "sell") for p in self.pending):
            return True
        return False

    def _is_top_ranked(self, asset: str, score: float, t: int) -> bool:
        for other, st in self.assets.items():
            if other == asset or st.last_t < t - STEP_MS:
                continue
            if st.last_qualifies and st.last_score > score * 1.04:
                return False
        return True

    def _breadth_count(self, t: int) -> int:
        """Count how many assets show constructive 4h-12h alt-vs-BTC trend."""
        cnt = 0
        for st in self.assets.values():
            if st.last_t >= t - STEP_MS and len(st.closes) >= WARMUP_CANDLES:
                if st.last_ret_4h >= 0.008 and st.last_ret_med >= 0.006 and st.ema_fast > st.ema_med:
                    cnt += 1
        return cnt

    def _fallback_metric_at_prev_step(self, st: AssetState, t: int) -> Optional[float]:
        """Return an asset's fallback stability metric at the last completed step (t - STEP_MS)."""
        prev_step_t = t - STEP_MS
        if st.last_t == t:
            return st.prev_fb_metric if st.prev_t == prev_step_t else st.last_fb_metric
        if st.last_t == prev_step_t:
            return st.last_fb_metric
        return None

    def _fallback_candidate_rank(self, asset: str, t: int) -> bool:
        """Pick the most reliable and least-weak asset on a synchronized timestamp."""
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

    def _should_exit(self, asset: str, st: AssetState, pos: PositionInfo, close_p: int, progress: int) -> bool:
        # 1. Pre-close flattening
        if progress >= FLATTEN_STEP:
            return True

        gain = (close_p - pos.entry_price) / float(pos.entry_price)
        if close_p > pos.peak_close:
            pos.peak_close = close_p
        dd_from_peak = (pos.peak_close - close_p) / float(pos.peak_close)
        held_steps = progress - pos.entry_step

        # Tight exit management for fallback eligibility probe
        if pos.is_fallback:
            if gain >= FALLBACK_PROMOTE_GAIN and st.ema_fast > st.ema_med and st.last_ret_4h > 0.010:
                pos.is_fallback = False
            else:
                if gain <= -FALLBACK_HARD_STOP:
                    return True
                if held_steps >= FALLBACK_MAX_HOLD:
                    return True
                return False

        # 2. Volatility-bounded hard stop loss
        hard_stop = min(MAX_HARD_STOP, max(MIN_HARD_STOP, HARD_STOP_VOL_MULT * st.last_vol_4h))
        if gain <= -hard_stop:
            return True

        # 3. Volatility-scaled trailing stop (gives healthy trends breathing room)
        trail = min(TRAIL_MAX, max(TRAIL_MIN, TRAIL_VOL_MULT * st.last_vol_4h))
        if gain >= TRAIL_TIGHT_GAIN:
            trail *= TRAIL_TIGHT_MULT
        if dd_from_peak >= trail:
            return True

        # 4. Confirmed trend-break exit (after brief grace period)
        if held_steps >= 4:
            if st.ema_fast < st.ema_med * 0.996 and st.last_ret_4h < -0.008:
                return True
            if gain < 0.015 and close_p < st.ema_med * 0.994 and st.ret(8) < -0.010:
                return True

        # 5. Time stop if momentum stalls without clearing round-trip fee
        if held_steps >= TIME_STOP_STEPS and gain < TIME_STOP_MIN_GAIN:
            return True

        return False

    def decide_line(self, raw_line: str) -> str:
        """Parse one candle line and return exactly one JSON decision line."""
        try:
            obj = json.loads(raw_line)
        except (ValueError, RecursionError):
            return HOLD_JSON
        if not isinstance(obj, dict):
            return HOLD_JSON

        asset = obj.get("asset")
        t = obj.get("t")
        open_s = obj.get("open")
        high_s = obj.get("high")
        low_s = obj.get("low")
        close_s = obj.get("close")

        if not isinstance(asset, str) or not asset or type(t) is not int or t < 0:
            return HOLD_JSON
        for s in (open_s, high_s, low_s, close_s):
            if not (isinstance(s, str) and s.isascii() and s.isdigit() and 1 <= len(s) <= 20):
                return HOLD_JSON

        o, h, l, c = int(open_s), int(high_s), int(low_s), int(close_s)
        if o <= 0 or c <= 0:
            return HOLD_JSON

        if self.first_t is None:
            self.first_t = t
        if self.last_step_t is None or t != self.last_step_t:
            self.last_step_t = t
            self.step_count += 1
        progress = self._progress(t)

        # Reconcile pending orders filling at this candle's open (or rejected via no_candle)
        self._reconcile_pending(asset, t, o, progress)

        # Update market state
        self.latest_close[asset] = c
        st = self.assets.setdefault(asset, AssetState())
        st.update(t, o, h, l, c)
        broad_ok, lone_ok, score = self._evaluate_asset(st, o, c)
        st.last_qualifies = broad_ok
        st.last_lone_qualifies = lone_ok
        st.last_score = score

        # Final step orders never fill
        if progress >= WINDOW_STEPS - 1:
            return HOLD_JSON

        # Case 1: Manage existing position in this asset
        held_qty = self.qty.get(asset, 0)
        if held_qty > 0:
            pos = self.positions.get(asset)
            if pos is None:
                pos = PositionInfo(entry_price=o, entry_step=progress, peak_close=c)
                self.positions[asset] = pos
            if self._should_exit(asset, st, pos, c, progress):
                decision = self._queue_sell_all(asset, c, t)
                if decision is not None:
                    return decision
            return HOLD_JSON

        # Case 2: Only enter when completely flat with no pending orders
        if self._has_open_or_pending_position():
            return HOLD_JSON

        # Case 2a: Normal high-conviction trend entry
        if (
            progress < NO_NEW_ENTRY_STEP
            and progress >= st.cooldown_until
            and progress >= self.global_cooldown_until
        ):
            breadth = self._breadth_count(t)
            can_enter = (broad_ok and breadth >= 2) or lone_ok
            if can_enter and self._is_top_ranked(asset, score, t):
                if breadth >= 2 and st.last_er_4h >= 0.42:
                    pct = STRONG_BUY_PCT
                elif breadth >= 2:
                    pct = BASE_BUY_PCT
                else:
                    pct = LONE_BUY_PCT
                decision = self._queue_buy(asset, pct, t, is_fallback=False)
                if decision is not None:
                    return decision

        # Case 2b: Eligibility fallback (guarantees >= 1 filled trade in flat/down windows)
        if self.filled_trades == 0 and FALLBACK_START_STEP <= progress < WINDOW_STEPS - 1:
            if progress >= FALLBACK_PANIC_STEP:
                min_rejects = min(
                    (ost.no_candle_rejects for ost in self.assets.values() if ost.last_t >= t - STEP_MS),
                    default=0,
                )
                allow_fallback = (st.no_candle_rejects <= min_rejects) or (progress >= WINDOW_STEPS - 4)
            else:
                green_or_forced = (c >= o) or (progress >= FALLBACK_FORCE_STEP)
                allow_fallback = green_or_forced and self._fallback_candidate_rank(asset, t)
            if allow_fallback:
                decision = self._queue_buy(asset, FALLBACK_BUY_PCT, t, is_fallback=True)
                if decision is not None:
                    return decision

        return HOLD_JSON


def main() -> None:
    bot = BtcLedgerBot()
    src = sys.stdin.buffer
    out = sys.stdout
    while True:
        raw = src.readline()
        if not raw:
            return
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        out.write(bot.decide_line(line))
        out.flush()


if __name__ == "__main__":
    main()
