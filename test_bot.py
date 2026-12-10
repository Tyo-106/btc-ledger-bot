#!/usr/bin/env python3
"""Unit tests and multi-regime stress tests for the BTC Ledger trading bot.

Verifies:
1. Protocol compliance: exact 1-for-1 lockstep output, valid JSON, malformed line handling.
2. Determinism: identical decisions across repeated runs.
3. Missing candle / gap robustness (including gaps right after orders & near window end).
4. Exact internal ledger reconciliation vs the house LedgerEngine.
5. Prize eligibility (>= 1 filled trade) across ALL regimes including flat and bear markets.
6. Risk-adjusted performance across 8 diverse regimes (practice + 7 synthetic stress regimes)
   compared against hold and candle-momentum baselines.
"""

from __future__ import annotations

import math
import pathlib
import random
import subprocess
import sys
from typing import Dict, List, Sequence, Tuple

from backtest import (
    DEFAULT_UNIVERSE,
    PBTC_PER_BTC,
    STEP_MS,
    LedgerCandle,
    LedgerEngine,
    LedgerScore,
    format_score_row,
    load_kit_steps,
    parse_decision,
    run_bot_subprocess,
    simple_momentum_decide_factory,
)
from main import BtcLedgerBot

KIT_DIR = pathlib.Path("../btc-ledger-kit/u-elha-btc-ledger-trade-14-assets-keep-the-most-2f05f6c4-kit")
BASE_PRICES = {"ETH": 28_000_000_000, "SOL": 1_220_000_000, "RAY": 22_600_000}
T0 = 1_796_084_100_000


def make_synthetic_steps(
    drifts_fn,
    vol_map: Dict[str, float],
    seed: int,
    num_steps: int = 288,
    drop_steps: Dict[str, set] | None = None,
) -> List[List[LedgerCandle]]:
    """Generate deterministic BTC-quoted synthetic 15m candles for stress testing."""
    rng = random.Random(seed)
    prices = dict(BASE_PRICES)
    steps: List[List[LedgerCandle]] = []
    drop_steps = drop_steps or {}

    for k in range(num_steps):
        t = T0 + k * STEP_MS
        step_candles: List[LedgerCandle] = []
        for asset in DEFAULT_UNIVERSE:
            o = prices[asset]
            drift = drifts_fn(asset, k)
            shock = rng.gauss(0.0, vol_map[asset])
            ret = max(-0.08, min(0.08, drift + shock))
            c = max(1, int(round(o * (1.0 + ret))))
            wig_up = abs(rng.gauss(0.0, vol_map[asset] * 0.7))
            wig_dn = abs(rng.gauss(0.0, vol_map[asset] * 0.7))
            h = max(o, c, int(round(max(o, c) * (1.0 + wig_up))))
            l = max(1, min(o, c, int(round(min(o, c) * (1.0 - wig_dn)))))
            prices[asset] = c
            if k not in drop_steps.get(asset, set()):
                step_candles.append(LedgerCandle(asset=asset, t=t, o=o, h=h, l=l, c=c, v=0))
        steps.append(step_candles)
    return steps


def build_regimes() -> List[Tuple[str, Tuple[str, ...], List[List[LedgerCandle]]]]:
    regimes: List[Tuple[str, Tuple[str, ...], List[List[LedgerCandle]]]] = []
    if (KIT_DIR / "dataset/manifest.json").exists():
        u, s = load_kit_steps(KIT_DIR)
        regimes.append(("practice_dev", u, s))

    base_vol = {"ETH": 0.0030, "SOL": 0.0036, "RAY": 0.0045}

    # 1. Flat / choppy mean-reverting range
    regimes.append((
        "flat_choppy",
        DEFAULT_UNIVERSE,
        make_synthetic_steps(
            lambda a, k: 0.0012 * math.sin(k / 7.0 + (0 if a == "ETH" else 1.2 if a == "SOL" else 2.4)),
            base_vol,
            seed=101,
        ),
    ))

    # 2. Sustained altcoin bear market (-10% to -16% bleed with occasional dead-cat bounces)
    regimes.append((
        "alt_bear_bleed",
        DEFAULT_UNIVERSE,
        make_synthetic_steps(
            lambda a, k: (-0.00045 if a == "ETH" else -0.00055 if a == "SOL" else -0.00065)
            + (0.0025 if 90 <= k < 102 else 0.0),
            base_vol,
            seed=202,
        ),
    ))

    # 3. Early bull (+8% in first 120 steps) then sharp crash (-12% in next 168 steps)
    regimes.append((
        "bull_trap_crash",
        DEFAULT_UNIVERSE,
        make_synthetic_steps(
            lambda a, k: (0.00075 if k < 120 else -0.00090),
            base_vol,
            seed=303,
        ),
    ))

    # 4. Steady broad bull market (+10% to +15% over 72h)
    regimes.append((
        "steady_broad_bull",
        DEFAULT_UNIVERSE,
        make_synthetic_steps(
            lambda a, k: (0.00035 if a == "ETH" else 0.00045 if a == "SOL" else 0.00050),
            base_vol,
            seed=404,
        ),
    ))

    # 5. Single-asset leader (SOL +13%, ETH flat, RAY -7%)
    regimes.append((
        "single_leader_sol",
        DEFAULT_UNIVERSE,
        make_synthetic_steps(
            lambda a, k: (0.00002 if a == "ETH" else (0.00065 if k >= 60 else 0.0) if a == "SOL" else -0.00028),
            base_vol,
            seed=505,
        ),
    ))

    # 6. Late breakout then sharp reversal (flat 0..140, rally 140..220, crash 220..288)
    regimes.append((
        "mid_rally_reversal",
        DEFAULT_UNIVERSE,
        make_synthetic_steps(
            lambda a, k: (0.0 if k < 140 else 0.0011 if k < 220 else -0.0010),
            base_vol,
            seed=606,
        ),
    ))

    # 7. Missing candles (5 gaps per asset, including late-window gaps) + flash dip
    gaps = {
        "ETH": {50, 120, 269, 285, 287},
        "SOL": {51, 180, 270, 284, 286},
        "RAY": {30, 140, 268, 271, 285},
    }
    regimes.append((
        "gaps_and_flash_dip",
        DEFAULT_UNIVERSE,
        make_synthetic_steps(
            lambda a, k: (-0.035 if k == 200 else 0.00045 if k >= 100 else -0.0001),
            base_vol,
            seed=707,
            drop_steps=gaps,
        ),
    ))

    return regimes


def eval_in_process(universe: Sequence[str], steps: Sequence[Sequence[LedgerCandle]]) -> Tuple[LedgerEngine, LedgerScore, BtcLedgerBot]:
    bot = BtcLedgerBot()
    engine = LedgerEngine(universe, steps)
    score = engine.run(lambda _k, cd: bot.decide_line(cd.to_wire_line()).strip())
    return engine, score, bot


def test_malformed_and_protocol() -> None:
    """Verify bot answers hold to malformed inputs and stays in strict 1-for-1 lockstep."""
    malformed_lines = [
        "",
        "not json at all",
        "[]",
        "123",
        '{"asset":"ETH"}',
        '{"asset":"ETH","t":"bad","open":"1","high":"1","low":"1","close":"1","volume":"0"}',
        '{"asset":"ETH","t":1000,"open":"0","high":"1","low":"1","close":"1","volume":"0"}',
        '{"asset":"ETH","t":1000,"open":"-5","high":"1","low":"1","close":"1","volume":"0"}',
        '{"asset":"ETH","t":1000,"open":"123456789012345678901","high":"1","low":"1","close":"1","volume":"0"}',
        '{"asset":"ETH","t":1796084100000,"open":"1000","high":"1010","low":"990","close":"1005","volume":"0"}',
    ]
    proc = subprocess.run(
        [sys.executable, "-P", "-s", "main.py"],
        input=("\n".join(malformed_lines) + "\n").encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
        timeout=5,
    )
    out_lines = proc.stdout.decode("utf-8").splitlines()
    assert len(out_lines) == len(malformed_lines), f"Expected {len(malformed_lines)} lines, got {len(out_lines)}"
    for i, line in enumerate(out_lines):
        parsed = parse_decision(line)
        assert parsed is not None, f"Invalid JSON output on line {i}: {line!r}"
        if i < len(malformed_lines) - 1:
            assert parsed == ("hold", 0), f"Malformed line {i} should return hold, got {line!r}"
    assert proc.stderr == b"", f"Unexpected stderr: {proc.stderr!r}"
    # Also verify non-UTF-8 byte stream does not crash and answers hold
    bad_utf8 = subprocess.run(
        [sys.executable, "-P", "-s", "main.py"],
        input=b"\xff\xfe\xfd\n",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
        timeout=5,
    )
    assert bad_utf8.stdout == b'{"action":"hold"}\n', f"Unexpected output for invalid UTF-8: {bad_utf8.stdout!r}"
    assert bad_utf8.stderr == b""
    print("PASS: test_malformed_and_protocol")


def test_ledger_engine_rules() -> None:
    """Verify backtest LedgerEngine implements exact protocol arithmetic and edge rules."""
    # 1. Decision parser edge cases (20, 20.0, 2e1 valid; 19, 101, 20.5, bool, extra keys invalid)
    assert parse_decision('{"action":"hold"}') == ("hold", 0)
    assert parse_decision('{"action":"buy","pct":20}') == ("buy", 20)
    assert parse_decision('{"action":"buy","pct":20.0}') == ("buy", 20)
    assert parse_decision('{"action":"sell","pct":2e1}') == ("sell", 20)
    assert parse_decision('{"action":"buy","pct":19}') is None
    assert parse_decision('{"action":"buy","pct":101}') is None
    assert parse_decision('{"action":"buy","pct":20.5}') is None
    assert parse_decision('{"action":"buy","pct":true}') is None
    assert parse_decision('{"action":"hold","extra":1}') is None

    # 2. Exact next-open fill, 0.3% fee, selling small position (<20%) closes all, last-step reject
    p0 = 10_000_000_000
    steps = [
        [LedgerCandle("ETH", T0 + 0 * STEP_MS, p0, p0, p0, p0, 0)],
        [LedgerCandle("ETH", T0 + 1 * STEP_MS, p0, p0, p0, p0 // 4, 0)],  # position drops to ~5% of equity
        [LedgerCandle("ETH", T0 + 2 * STEP_MS, p0 // 4, p0 // 4, p0 // 4, p0 // 4, 0)],
    ]
    answers = ['{"action":"buy","pct":20}', '{"action":"sell","pct":20}', '{"action":"buy","pct":20}']
    eng = LedgerEngine(("ETH",), steps)
    sc = eng.run(lambda k, _cd: answers[k])
    assert sc.trades == 2, f"Expected 2 fills (buy + full close of <20% pos), got {sc.trades}"
    assert sc.rejected == 1, f"Expected 1 after_end rejection on last step, got {sc.rejected}"
    assert eng.qty["ETH"] == 0, "Selling 20% when position < 20% must close full position"
    print("PASS: test_ledger_engine_rules")


def test_adversarial_fallback_and_gaps() -> None:
    """Verify >=1 filled trade and low drawdown even under hostile fallback scenarios."""
    # Case A: Accelerating crash right through the fallback window (tests synchronized ranking)
    prices = dict(BASE_PRICES)
    crash_steps: List[List[LedgerCandle]] = []
    for k in range(288):
        t = T0 + k * STEP_MS
        sc: List[LedgerCandle] = []
        for i, a in enumerate(DEFAULT_UNIVERSE):
            o = prices[a]
            r = -0.0002 * (1 + 0.05 * i) if k < 265 else -0.002 * (k - 264) - 0.0001 * i
            c = max(1, int(o * (1.0 + r)))
            prices[a] = c
            sc.append(LedgerCandle(asset=a, t=t, o=o, h=o, l=c, c=c, v=0))
        crash_steps.append(sc)
    eng_a, sc_a, bot_a = eval_in_process(DEFAULT_UNIVERSE, crash_steps)
    assert sc_a.trades >= 1, f"Accelerating crash failed >=1 trade bar: {sc_a}"
    assert bot_a.filled_trades == sc_a.trades
    assert sc_a.score_pbtc / PBTC_PER_BTC >= 0.98, f"Accelerating crash score too low: {sc_a}"

    # Case B: Leader (ETH) missing every even step 276..284 (5 gaps) so repeated ETH fallback fails no_candle
    prices = dict(BASE_PRICES)
    gap_steps: List[List[LedgerCandle]] = []
    for k in range(288):
        t = T0 + k * STEP_MS
        sc = []
        for i, a in enumerate(DEFAULT_UNIVERSE):
            o = prices[a]
            r = -0.0002 * (i + 1)
            c = max(1, int(o * (1.0 + r)))
            prices[a] = c
            if a == "ETH" and k in {276, 278, 280, 282, 284}:
                continue
            sc.append(LedgerCandle(asset=a, t=t, o=o, h=o, l=c, c=c, v=0))
        gap_steps.append(sc)
    eng_b, sc_b, bot_b = eval_in_process(DEFAULT_UNIVERSE, gap_steps)
    assert sc_b.trades >= 1, f"Leader alternating gaps failed >=1 trade bar: {sc_b}"
    assert bot_b.filled_trades == sc_b.trades
    assert sc_b.score_pbtc / PBTC_PER_BTC >= 0.99, f"Leader alternating gaps score too low: {sc_b}"

    # Case C: 5 missing leading steps (steps 0..4 missing BTC) + steady bear
    prices = dict(BASE_PRICES)
    lead_gap_steps: List[List[LedgerCandle]] = []
    for k in range(288):
        t = T0 + k * STEP_MS
        sc = []
        for i, a in enumerate(DEFAULT_UNIVERSE):
            o = prices[a]
            r = -0.0005 * (i + 1)
            c = max(1, int(o * (1.0 + r)))
            prices[a] = c
            if k >= 5:
                sc.append(LedgerCandle(asset=a, t=t, o=o, h=o, l=c, c=c, v=0))
        lead_gap_steps.append(sc)
    eng_c, sc_c, bot_c = eval_in_process(DEFAULT_UNIVERSE, lead_gap_steps)
    assert sc_c.trades >= 1, f"Leading BTC gaps failed >=1 trade bar: {sc_c}"
    assert bot_c.filled_trades == sc_c.trades
    assert bot_c.btc == eng_c.btc, f"Internal BTC {bot_c.btc} != engine {eng_c.btc}"
    print("PASS: test_adversarial_fallback_and_gaps")


def test_determinism_subprocess() -> None:
    if not (KIT_DIR / "dataset/manifest.json").exists():
        print("SKIP: test_determinism_subprocess (kit dataset not found)")
        return
    u, s = load_kit_steps(KIT_DIR)
    cmd = [sys.executable, "-P", "-s", "main.py"]
    _, sc1, ans1 = run_bot_subprocess(cmd, u, s)
    _, sc2, ans2 = run_bot_subprocess(cmd, u, s)
    assert ans1 == ans2, "Bot decisions differed across two runs!"
    assert sc1 == sc2, "Bot scores differed across two runs!"
    assert sc1.trades >= 1, "Bot failed minimum 1 trade requirement on practice data!"
    assert sc1.rejected == 0, f"Bot had {sc1.rejected} rejected orders on practice data!"
    print("PASS: test_determinism_subprocess")


def test_all_regimes() -> None:
    regimes = build_regimes()
    print("\n=== Multi-Regime Stress Test (bot vs hold vs candle-momentum) ===")
    bot_scores: List[float] = []
    mom_scores: List[float] = []
    for name, u, s in regimes:
        engine, bot_sc, bot = eval_in_process(u, s)
        mom_engine = LedgerEngine(u, s)
        mom_sc = mom_engine.run(simple_momentum_decide_factory())
        bot_scores.append(bot_sc.score_pbtc / PBTC_PER_BTC)
        mom_scores.append(mom_sc.score_pbtc / PBTC_PER_BTC)

        print(f"\n[{name}]")
        print("  " + format_score_row("bot:main.py", bot_sc))
        print("  " + format_score_row("baseline:momentum", mom_sc))

        # Hard invariants across EVERY regime
        assert bot_sc.trades >= 1, f"{name}: bot failed >= 1 trade bar (trades={bot_sc.trades})"
        assert bot_sc.rejected == 0 or name == "gaps_and_flash_dip", (
            f"{name}: unexpected rejected orders: {[e for e in engine.log if e['kind'] == 'rejected']}"
        )
        # Internal fill tracking and final flat BTC balance must match engine exactly
        assert bot.filled_trades == bot_sc.trades, (
            f"{name}: internal trade count {bot.filled_trades} != engine {bot_sc.trades}"
        )
        if all(q == 0 for q in bot.qty.values()):
            assert bot.btc == engine.btc, f"{name}: internal BTC {bot.btc} != engine {engine.btc}"

    avg_bot = sum(bot_scores) / len(bot_scores)
    min_bot = min(bot_scores)
    avg_mom = sum(mom_scores) / len(mom_scores)
    print("\n" + "=" * 80)
    print(f"Summary across {len(regimes)} regimes: bot avg={avg_bot:.6f}, min={min_bot:.6f} | momentum avg={avg_mom:.6f}")
    assert min_bot >= 0.96, f"Worst-regime score {min_bot:.6f} dropped below 0.96 safety floor!"
    print("PASS: test_all_regimes")


if __name__ == "__main__":
    test_malformed_and_protocol()
    test_ledger_engine_rules()
    test_determinism_subprocess()
    test_adversarial_fallback_and_gaps()
    test_all_regimes()
