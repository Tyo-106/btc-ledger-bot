# Strategy: Cash-First Selective Momentum & Drawdown Control

## 1. Objective & Structural Constraints

The `btc-ledger/v1` competition replays 288 fifteen-minute candles (72 hours) of `ETH`, `SOL`, and `RAY` quoted in BTC (`pBTC`, $10^{-12}$ BTC), starting with 1.0 BTC of paper capital. Every buy or sell must be a whole percent `N` in `[20, 100]` of total holdings, fills at the asset's next candle open, and incurs a 0.3% fee (roughly 0.6% per round trip).

Ranking is determined by:

$$\text{score} = \left\lfloor F \times (1 - D) \right\rfloor$$

where $F$ is final BTC after closing any open positions at the end, and $D$ is the worst peak-to-trough drawdown across the step-by-step equity curve. Entries with zero filled trades rank below every entry that traded and are ineligible for prizes.

This scoring rule makes **drawdown protection as important as upside return**: a 5% drawdown that recovers to 1.00 BTC still scores only 0.95 BTC, and frequent churn at 0.3% per side rapidly compounds fee drag.

## 2. Core Decision Architecture

The bot in `main.py` follows a **BTC-cash-first defensive trend-following** design:

- **Default state is 100% BTC cash.** Capital is deployed only when multi-horizon momentum, trend efficiency, and market structure indicate a move strong enough to clear ~0.6% round-trip fees plus drawdown risk.
- **Single-position concentration with capped sizing.** At most one altcoin position is held at a time, sized between **30% and 40%** of total holdings (or **20%** for the late-window eligibility probe). Keeping 60%–80% in BTC directly bounds portfolio-level drawdown if an altcoin suddenly reverses against BTC.
- **Exact internal ledger reconciliation.** On every incoming candle, the bot mirrors the house `LedgerEngine` integer math (`pBTC` and $10^{-12}$ asset quantities, 30 bps fee flooring, next-open fills, and `no_candle` rejections when expected timestamps or universe-order lines are missing).

## 3. Signal Evaluation & Entry Rules

After a 24-candle (6-hour) warmup so short- and medium-horizon indicators are distinct, each incoming candle updates three EMAs (`ema_fast` = 8 bars / 2h, `ema_med` = 24 bars / 6h, `ema_slow` = 56 bars / 14h) and computes:

1. **Multi-horizon BTC-denominated returns:**
   - 4h return (`16` bars) $\ge +1.4\%$
   - Medium return (up to 12h / `48` bars) $\ge +1.8\%$
   - Long return (up to 24h / `96` bars) $\ge +1.2\%$
2. **Trend quality & efficiency:**
   - Rising EMA stack (`ema_fast > ema_med * 1.001`, `ema_med > ema_slow * 1.0005`, and 6-bar rising `ema_med`)
   - Kaufman Efficiency Ratio over 4h $\ge 0.36$ and over 8h $\ge 0.28$ (filters out choppy whipsaws)
   - Risk-adjusted 4h return (`ret_4h / vol_4h`) $\ge 3.2$
3. **Volatility & anti-chasing filters:**
   - 4h realized 15m close-to-close volatility $\le 1.3\%$
   - Close near 12h high (`>= 99.2%` of 12h high close) and above `ema_fast * 0.999`
   - Rejects overextended blow-offs (`close / ema_med <= 1.045`, `close / ema_slow <= 1.065`, single-bar jump $\le +3.0\%$, current bar not sharply red $\ge -0.25\%$)
4. **Cross-asset breadth & relative strength ranking:**
   - Counts how many assets show constructive 4h–12h alt-vs-BTC trends (`breadth`).
   - **Broad altcoin strength (`breadth >= 2`):** enters the top-ranked asset at **35%** (or **40%** when 4h efficiency ratio $\ge 0.42$).
   - **Idiosyncratic lone-asset breakout (`breadth < 2`):** requires stricter confirmation (`n >= 32`, `ret_4h >= +2.0%`, `ret_med >= +3.0%`, `er_8h >= 0.38`) and allocates a smaller **30%**.
   - No new normal entries are opened after step `272` (4 hours before window end).

## 4. Exit Discipline & Risk Controls

Once in a position, exits are always full closes (`{"action":"sell","pct":100}`), kept intentionally minimal to avoid churning healthy trends into 0.6% round-trip fee drag:

1. **Volatility-bounded hard stop:** Exits if unrealized return from entry open drops below $-\text{clamp}(4.5 \times \text{vol}_{4\text{h}}, 1.6\%, 2.4\%)$.
2. **Volatility-scaled trailing stop:** Tracks peak close since entry and exits on a pullback of $\text{clamp}(6.5 \times \text{vol}_{4\text{h}}, 2.4\%, 3.4\%)$ from peak close, tightened by `0.80x` once unrealized gain reaches $\ge +6.5\%$.
3. **No premature time-stop, EMA-whipsaw, or early pre-close flatten:** Earlier exit experiments showed that a 6-hour stall time stop (`< +0.8%`) and short-horizon EMA pullback exits repeatedly stopped out steady bull-market winners into fee churn, while forcing pre-close flattening 4 steps early forfeited the final hour of trending moves for zero fee savings (since the ledger engine closes any open position at the final close with the exact same 0.3% fee, and the filled buy already satisfies the $\ge 1$ trade requirement). Stops continue protecting open positions through step `286`.
4. **Asymmetric cooldowns:** After a net profitable exit (`> +0.7%`), that asset enters an 8-step (2-hour) cooldown. After a losing exit, that asset enters a 16-step (4-hour) cooldown and a global 8-step cooldown prevents immediate re-entry into choppy whipsaw.

## 5. Guaranteed Trade Eligibility Fallback

Because zero filled trades makes an entry ineligible for prizes, if no normal trade has filled by step `268` (20 steps before the end), the bot activates a minimal-risk eligibility probe:

- **Synchronized asset selection:** Ranks candidate assets on the last completed step (`t - 15m`) by fewest observed `no_candle` rejections and highest stability (`ret_2h - 0.8 * vol_4h`), eliminating stale-vs-fresh timestamp bias during monotonic selloffs and automatically routing around gapped assets.
- **Timing:** Prefers a green candle (`close >= open`) between steps `268–274`, forces entry on the top-ranked candidate at step `275–279`, and escalates to an unconditional safety net from step `280` onward (prioritizing assets with the fewest gaps) so eligibility is preserved even under severe crashes or repeated missing candles.
- **Tight risk bounds:** Allocates the minimum allowed **20%** of holdings, with a **0.5% hard stop** and a **2-step (30-minute) max hold** (unless the probe organically breaks out $\ge +1.5\%$ with bullish trend confirmation, in which case it promotes to normal trend management).

## 6. Protocol Safety & Determinism

- Pure Python standard library (`json`, `math`, `sys`, `collections`, `dataclasses`, `typing`), zero network access, zero randomness, zero external files read at runtime.
- Strict 1-for-1 lockstep stdin/stdout JSON handling with immediate flush and prompt exit on EOF.
- Any malformed JSON, non-UTF-8 byte sequence, missing field, or out-of-range price returns `{"action":"hold"}` without crashing or emitting stderr.
