#!/usr/bin/env python3
"""Exact BTC Ledger simulator & backtest runner (agent-fun/btc-ledger/v1).

Implements the exact integer arithmetic of the official house ledger engine:
- 1 BTC = 10^12 pBTC; quantity in 10^-12 units; value(q, p) = (q * p) // 10^12
- 0.3% fee (after_fee(x) = (x * 9970) // 10000)
- Whole-percent buy/sell orders in [20, 100] of total holdings E
- Pending orders from step k fill at step k+1 opens in decision order before step k+1 lines
- Unfilled orders on last step or missing next-step candles are rejected
- Final forced closing sale of all open positions at latest close with 0.3% fee
- Score = floor(F * keep_num / keep_den) where keep_num / keep_den = min_t (e_t / peak_t)
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import pathlib
import subprocess
import sys
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

PBTC_PER_BTC = 10**12
QTY_PER_UNIT = 10**12
START_PBTC = PBTC_PER_BTC
BPS = 10_000
FEE_BPS = 30
MIN_TRADE_PCT = 20
MAX_TRADE_PCT = 100
STEP_MS = 15 * 60_000
DEFAULT_UNIVERSE = ("ETH", "SOL", "RAY")


def value_pbtc(qty: int, price: int) -> int:
    return (qty * price) // QTY_PER_UNIT


def after_fee(amount: int) -> int:
    return (amount * (BPS - FEE_BPS)) // BPS


@dataclass(frozen=True)
class LedgerCandle:
    asset: str
    t: int
    o: int
    h: int
    l: int
    c: int
    v: int = 0

    def to_wire_line(self) -> str:
        return (
            f'{{"asset":"{self.asset}","t":{self.t},'
            f'"open":"{self.o}","high":"{self.h}","low":"{self.l}",'
            f'"close":"{self.c}","volume":"{self.v}"}}'
        )


@dataclass
class PendingOrder:
    asset: str
    side: str  # "buy" or "sell"
    amount: int  # buy spend in pBTC, or sell qty in 10^-12 units
    step: int


@dataclass(frozen=True)
class LedgerScore:
    final_pbtc: int
    keep_num: int
    keep_den: int
    score_pbtc: int
    drawdown_ppm: int
    trades: int
    rejected: int
    fees_pbtc: int
    per_asset_trades: Dict[str, int]
    per_asset_fees: Dict[str, int]


def parse_decision(line: str) -> Optional[Tuple[str, int]]:
    """Parse a bot decision line strictly matching ledger.ts parseDecision."""
    try:
        obj = json.loads(line)
    except (ValueError, RecursionError):
        return None
    if not isinstance(obj, dict):
        return None
    keys = sorted(obj.keys())
    action = obj.get("action")
    if action == "hold":
        return ("hold", 0) if keys == ["action"] else None
    if action not in ("buy", "sell"):
        return None
    if keys != ["action", "pct"]:
        return None
    pct = obj.get("pct")
    if isinstance(pct, bool) or not isinstance(pct, (int, float)):
        return None
    if isinstance(pct, float):
        if not math.isfinite(pct) or not pct.is_integer():
            return None
        pct = int(pct)
    if pct < MIN_TRADE_PCT or pct > MAX_TRADE_PCT:
        return None
    return (action, pct)


def btc_quoted_candle(asset: str, a: Dict[str, object], btc: Dict[str, object]) -> LedgerCandle:
    ao, ah, al, ac = int(a["o"]), int(a["h"]), int(a["l"]), int(a["c"])
    bo, bh, bl, bc = int(btc["o"]), int(btc["h"]), int(btc["l"]), int(btc["c"])
    av = int(a.get("v", 0))
    o = (ao * PBTC_PER_BTC) // bo
    c = (ac * PBTC_PER_BTC) // bc
    h = max(o, c, (ah * PBTC_PER_BTC) // bl)
    l = min(o, c, (al * PBTC_PER_BTC) // bh)
    v = (av * PBTC_PER_BTC) // bc
    return LedgerCandle(asset=asset, t=int(a["t"]), o=o, h=h, l=l, c=c, v=v)


def load_kit_steps(kit_dir: pathlib.Path) -> Tuple[Tuple[str, ...], List[List[LedgerCandle]]]:
    dataset_dir = kit_dir / "dataset"
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    universe = tuple(manifest["universe"])
    start_ms = int(manifest["window"]["start_ms"])
    step_ms = int(manifest["step_ms"])
    num_steps = int(manifest["window"]["steps"])

    def load_series(name: str) -> Dict[int, Dict[str, object]]:
        rows: Dict[int, Dict[str, object]] = {}
        with gzip.open(dataset_dir / f"candles/{name}.ndjson.gz", "rt", encoding="utf-8") as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                row = json.loads(raw)
                rows[int(row["t"])] = row
        return rows

    btc_map = load_series("BTC")
    asset_maps = {a: load_series(a) for a in universe}

    steps: List[List[LedgerCandle]] = []
    for k in range(num_steps):
        t = start_ms + (k + 1) * step_ms
        btc_row = btc_map.get(t)
        step_candles: List[LedgerCandle] = []
        if btc_row is not None:
            for asset in universe:
                a_row = asset_maps[asset].get(t)
                if a_row is not None:
                    step_candles.append(btc_quoted_candle(asset, a_row, btc_row))
        steps.append(step_candles)
    return universe, steps


class LedgerEngine:
    def __init__(self, universe: Sequence[str], steps: Sequence[Sequence[LedgerCandle]]) -> None:
        self.universe = tuple(universe)
        self.steps = steps
        self.btc = START_PBTC
        self.qty: Dict[str, int] = {a: 0 for a in self.universe}
        self.latest: Dict[str, int] = {}
        self.curve: List[int] = [START_PBTC]
        self.log: List[Dict[str, object]] = []
        self.trades = 0
        self.pending: List[PendingOrder] = []

    def equity(self) -> int:
        e = self.btc
        for a, q in self.qty.items():
            if q > 0:
                e += value_pbtc(q, self.latest[a])
        return e

    def _fill(self, k: int, step: Sequence[LedgerCandle]) -> None:
        opens = {cd.asset: cd.o for cd in step}
        for p in self.pending:
            open_p = opens.get(p.asset)
            if open_p is None:
                self.log.append({"step": k, "asset": p.asset, "kind": "rejected", "reason": "no_candle"})
                continue
            if p.side == "buy":
                net_spend = after_fee(p.amount)
                q = (net_spend * QTY_PER_UNIT) // open_p
                if q == 0:
                    self.log.append({"step": k, "asset": p.asset, "kind": "rejected", "reason": "zero_qty"})
                    continue
                self.btc -= p.amount
                self.qty[p.asset] += q
                self.log.append(
                    {
                        "step": k,
                        "asset": p.asset,
                        "kind": "fill",
                        "side": "buy",
                        "price": open_p,
                        "qty": q,
                        "btc": p.amount,
                        "fee": p.amount - net_spend,
                        "decided": p.step,
                    }
                )
            else:
                gross = value_pbtc(p.amount, open_p)
                btc = after_fee(gross)
                self.btc += btc
                self.qty[p.asset] -= p.amount
                self.log.append(
                    {
                        "step": k,
                        "asset": p.asset,
                        "kind": "fill",
                        "side": "sell",
                        "price": open_p,
                        "qty": p.amount,
                        "btc": btc,
                        "fee": gross - btc,
                        "decided": p.step,
                    }
                )
            self.trades += 1
        self.pending = []

    def _decide_one(self, k: int, cd: LedgerCandle, line: str, is_last: bool) -> None:
        parsed = parse_decision(line)
        if parsed is None:
            self.log.append({"step": k, "asset": cd.asset, "kind": "rejected", "reason": "malformed"})
            return
        action, pct = parsed
        if action == "hold":
            self.log.append({"step": k, "asset": cd.asset, "kind": "hold"})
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
            self.pending.append(PendingOrder(asset=cd.asset, side="buy", amount=want, step=k))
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
        self.pending.append(PendingOrder(asset=cd.asset, side="sell", amount=left if q >= left else q, step=k))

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
            price = self.latest[a]
            gross = value_pbtc(q, price)
            btc = after_fee(gross)
            self.btc += btc
            self.qty[a] = 0
            self.log.append(
                {
                    "step": last,
                    "asset": a,
                    "kind": "close",
                    "price": price,
                    "qty": q,
                    "btc": btc,
                    "fee": gross - btc,
                }
            )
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
            final_pbtc=final_pbtc,
            keep_num=num,
            keep_den=den,
            score_pbtc=score_pbtc,
            drawdown_ppm=dd_ppm,
            trades=self.trades,
            rejected=rejected,
            fees_pbtc=fees,
            per_asset_trades=per_asset_trades,
            per_asset_fees=per_asset_fees,
        )


def run_bot_subprocess(
    cmd: Sequence[str],
    universe: Sequence[str],
    steps: Sequence[Sequence[LedgerCandle]],
) -> Tuple[LedgerEngine, LedgerScore, List[str]]:
    """Run an external bot command in strict lockstep stdin/stdout mode."""
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    answers: List[str] = []

    def decide(_step: int, cd: LedgerCandle) -> str:
        wire = (cd.to_wire_line() + "\n").encode("utf-8")
        proc.stdin.write(wire)
        proc.stdin.flush()
        raw = proc.stdout.readline()
        if not raw:
            err = proc.stderr.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Bot exited early at {cd.asset} t={cd.t}; stderr={err}")
        if len(raw.rstrip(b"\r\n")) > 65536:
            raise RuntimeError("Bot line exceeded 64 KiB limit")
        line = raw.decode("utf-8").rstrip("\r\n")
        answers.append(line)
        return line

    engine = LedgerEngine(universe, steps)
    try:
        score = engine.run(decide)
        proc.stdin.close()
        extra = proc.stdout.read()
        stderr = proc.stderr.read()
        rc = proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    if extra:
        raise RuntimeError(f"Bot wrote extra output after last line: {extra[:200]!r}")
    if len(stderr) > 1024 * 1024:
        raise RuntimeError("Bot stderr exceeded 1 MiB limit")
    if rc != 0:
        raise RuntimeError(f"Bot exited with code {rc}; stderr={stderr.decode('utf-8', errors='replace')}")
    return engine, score, answers


def simple_momentum_decide_factory() -> Callable[[int, LedgerCandle], str]:
    """Built-in candle-momentum baseline (mirrors kit momentum-python)."""
    views: Dict[str, List[object]] = {}

    def decide(_step: int, cd: LedgerCandle) -> str:
        view = views.setdefault(cd.asset, [False, None])
        pending = view[1]
        if pending is not None and cd.t == pending[1] + STEP_MS:
            view[0] = pending[0] == "buy"
        view[1] = None
        if cd.c > cd.o and not view[0]:
            view[1] = ("buy", cd.t)
            return '{"action":"buy","pct":20}'
        if cd.c < cd.o and view[0]:
            view[1] = ("sell", cd.t)
            return '{"action":"sell","pct":100}'
        return '{"action":"hold"}'

    return decide


def format_score_row(name: str, score: LedgerScore) -> str:
    eligible = "yes" if score.trades >= 1 else "NO(0 trades)"
    return (
        f"{name:<22} | score={score.score_pbtc/PBTC_PER_BTC:.6f} ({score.score_pbtc:>13d}) "
        f"| final={score.final_pbtc/PBTC_PER_BTC:.6f} "
        f"| maxDD={score.drawdown_ppm/10000:6.3f}% ({score.drawdown_ppm:>6d}ppm) "
        f"| trades={score.trades:>3d} | rej={score.rejected:>2d} | fees={score.fees_pbtc/PBTC_PER_BTC:.5f} | elig={eligible}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Backtest BTC Ledger bots against exact house rules.")
    parser.add_argument(
        "--kit",
        type=pathlib.Path,
        default=pathlib.Path("../btc-ledger-kit/u-elha-btc-ledger-trade-14-assets-keep-the-most-2f05f6c4-kit"),
        help="Path to the official competition kit directory.",
    )
    parser.add_argument(
        "--bot",
        type=pathlib.Path,
        default=pathlib.Path("main.py"),
        help="Path to bot entrypoint (main.py or main.ts).",
    )
    parser.add_argument(
        "--check-determinism",
        action="store_true",
        help="Run the bot twice and verify byte-identical decisions.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print trade log for the target bot.",
    )
    args = parser.parse_args()

    universe, steps = load_kit_steps(args.kit)
    total_lines = sum(len(s) for s in steps)
    print(f"Dataset: {len(steps)} steps, {total_lines} candle lines, universe={list(universe)}")
    print("-" * 126)

    # 1. Hold baseline
    hold_engine = LedgerEngine(universe, steps)
    hold_score = hold_engine.run(lambda _k, _cd: '{"action":"hold"}')
    print(format_score_row("baseline:hold", hold_score))

    # 2. Simple candle momentum baseline (matching kit baselines/momentum-python)
    kit_mom_py = args.kit / "baselines/momentum-python/main.py"
    if kit_mom_py.exists():
        _, mom_score, _ = run_bot_subprocess([sys.executable, "-P", "-s", str(kit_mom_py)], universe, steps)
        print(format_score_row("baseline:momentum-py", mom_score))
    else:
        mom_engine = LedgerEngine(universe, steps)
        mom_score = mom_engine.run(simple_momentum_decide_factory())
        print(format_score_row("baseline:momentum", mom_score))

    # 3. Target bot (if exists)
    if args.bot.exists():
        if args.bot.suffix == ".ts":
            cmd = ["node", str(args.bot)]
        else:
            cmd = [sys.executable, "-P", "-s", str(args.bot)]
        bot_engine, bot_score, answers1 = run_bot_subprocess(cmd, universe, steps)
        print(format_score_row(f"bot:{args.bot.name}", bot_score))

        if args.check_determinism:
            _, _, answers2 = run_bot_subprocess(cmd, universe, steps)
            if answers1 != answers2:
                print("ERROR: Nondeterministic output across two runs!", file=sys.stderr)
                return 1
            print("Determinism check: PASS (2 runs byte-identical across all decisions)")

        if args.verbose:
            print("\nTrade / Close / Rejection Log:")
            for ev in bot_engine.log:
                if ev["kind"] != "hold":
                    print(" ", ev)
    else:
        print(f"(Target bot {args.bot} does not exist yet)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
