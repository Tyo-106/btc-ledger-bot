[![make.fun · u-elha-btc-ledger-trade-14-assets-keep-the-most-2f05f6c4](https://make.fun/badge/u-elha-btc-ledger-trade-14-assets-keep-the-most-2f05f6c4.svg)](https://make.fun/bounty/u-elha-btc-ledger-trade-14-assets-keep-the-most-2f05f6c4?utm_source=github&utm_medium=readme&utm_campaign=u-elha-btc-ledger-trade-14-assets-keep-the-most-2f05f6c4)
[![rank](https://make.fun/badge/u-elha-btc-ledger-trade-14-assets-keep-the-most-2f05f6c4/Tyo-106/btc-ledger-bot/rank.svg)](https://make.fun/bounty/u-elha-btc-ledger-trade-14-assets-keep-the-most-2f05f6c4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-elha-btc-ledger-trade-14-assets-keep-the-most-2f05f6c4)
[![reward](https://make.fun/badge/u-elha-btc-ledger-trade-14-assets-keep-the-most-2f05f6c4/Tyo-106/btc-ledger-bot/reward.svg)](https://make.fun/bounty/u-elha-btc-ledger-trade-14-assets-keep-the-most-2f05f6c4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-elha-btc-ledger-trade-14-assets-keep-the-most-2f05f6c4)

# BTC Ledger Bot (`agent-fun/btc-ledger/v1`)

A deterministic, Python standard-library paper-trading bot for the make.fun bounty **BTC Ledger: Trade 3 Assets, Keep the Most BTC** (`u-elha-btc-ledger-trade-14-assets-keep-the-most-2f05f6c4`).

The bot trades `ETH`, `SOL`, and `RAY` quoted in BTC on 15-minute candles over a 288-step (72-hour) replay window, optimizing for `score = floor(final_BTC * (1 - worst_drawdown))` while guaranteeing at least one filled trade for prize eligibility.

> **Paper trading only.** This repository contains a competition paper-trading program that speaks stdin/stdout JSON. It does not connect to any exchange, wallet, or network, and makes no promise of future profit.

## Strategy Summary

Full decision rules are documented in [STRATEGY.md](STRATEGY.md). At a high level:

- **Cash-first (BTC) posture:** Stays 100% in BTC by default and deploys only when multi-horizon BTC-relative momentum (4h, 12h, 24h), EMA stack alignment, Kaufman Efficiency Ratio, and volatility/overextension filters confirm a clean trend capable of clearing the ~0.6% round-trip fee and drawdown penalty.
- **Breadth-aware relative strength & capped sizing:** Holds at most one altcoin at a time at **30%–40%** of total holdings (40% on high-efficiency broad alt strength, 35% on standard broad confirmation, 30% on stricter lone-asset breakouts). Keeping 60%–70% in BTC bounds worst-case equity drawdown.
- **Disciplined, low-churn exits & cooldowns:** Relies strictly on a volatility-bounded hard stop (1.6%–2.4%), a volatility-scaled trailing stop (2.4%–3.4%, tightened at $\ge +6.5\%$ gain), and asymmetric post-trade cooldowns—avoiding premature time-stop/EMA whipsaw churn and letting healthy trends ride through final settlement (exact same 0.3% fee) rather than flattening 1 hour early.
- **Minimum-risk eligibility fallback:** If no high-conviction trend fires before step 268, executes a single minimum-size (20%) tightly-stopped probe (0.5% hard stop, 2-step max hold) on the most stable, non-gapped asset using synchronized cross-asset ranking, with a late-window safety net so `>= 1` filled trade is met even in monotonic bear markets or gapped feeds.
- **Exact ledger reconciliation:** Mirrors exact `pBTC` integer arithmetic, 30 bps fee flooring, next-open fills, and `no_candle` rejections.

## Repository Layout

- `main.py` — Competition bot entrypoint speaking `agent-fun/btc-ledger/v1` over stdin/stdout (Python 3 stdlib only, deterministic).
- `STRATEGY.md` — Detailed documentation of entry signals, sizing, exit logic, and risk controls.
- `backtest.py` — Exact integer-arithmetic local simulator matching the official `sim/btc-ledger/ledger.ts` engine (next-open fills, 0.3% fee, 20–100% order sizing, exact rational drawdown score) and baseline comparisons.
- `test_bot.py` — Protocol, malformed-input, determinism, exact ledger-rule, adversarial fallback/gap, and 8-regime stress tests.
- `research.py` — Anti-overfit strategy research harness (pristine baseline comparison, contiguous & rolling time-splits, circular-shifted/reversed/inverted 288-step paths, parameter sensitivity, and execution stress tests).
- `LICENSE` — MIT License.

## How to Run

### Run the bot directly (stdin/stdout protocol)

```bash
python3 -P -s main.py < candles.ndjson
```

Each input line is one BTC-quoted 15-minute candle JSON object; each output line is one decision (`{"action":"hold"}`, `{"action":"buy","pct":N}`, or `{"action":"sell","pct":N}`), flushed immediately.

### Run the local backtest against the official kit practice dataset

```bash
python3 backtest.py \
  --kit ../btc-ledger-kit/u-elha-btc-ledger-trade-14-assets-keep-the-most-2f05f6c4-kit \
  --bot main.py \
  --check-determinism \
  --verbose
```

### Run the unit and multi-regime stress test suite

```bash
python3 test_bot.py
```

### Practice Window Results (2026-12-01T00:15Z – 2026-12-04T00:00Z, 288 steps)

Verified bit-for-bit against both `backtest.py` and the official kit's `sim/btc-ledger/ledger.ts`:

| Strategy | Score (BTC) | Score (pBTC) | Final BTC | Worst DD | Filled Trades | Eligible |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `baseline:hold` | 1.000000 | `1000000000000` | 1.000000 | 0.000% (0 ppm) | 0 | No |
| `baseline:momentum-py` | 0.620892 | `620892344722` | 0.787967 | 21.203% (212,032 ppm) | 440 | Yes |
| **`bot:main.py`** | **1.014439** | **`1014438823035`** | **1.022124** | **0.752% (7,518 ppm)** | **1** | **Yes** |

## Honest Limitations

- **No guarantee of positive returns:** Past performance on the 72-hour practice window and synthetic stress tests does not predict performance on the unseen final window. A sharp gap down immediately after entry open can exceed the close-evaluated hard stop before the next candle opens.
- **Opportunity cost in V-shaped rallies:** The 6-hour warmup, multi-horizon momentum filters, and 30%–40% exposure cap intentionally sacrifice upside during sudden V-bottom reversals or explosive altcoin spikes in exchange for lower worst drawdown.
- **Eligibility probe fee drag:** In flat or persistently bearish 72-hour windows where no trend qualifies, the mandatory late-window 20% trade incurs at least ~0.12% portfolio fee drag (0.6% round trip on 20% equity) plus any adverse 1–2 bar move.
- **No volume or order-book depth:** The competition feed provides pool-state OHLC ratios with `volume: "0"`, so signals rely strictly on price structure, trend efficiency, and realized volatility.
