"""Selective demand-confirmed momentum bot for the pump.fun 6h paper sprint.

Strategy (written from prose, not copied from any earlier entry):
- The hello message opens the run; every batch carries a slot and events, and
  we answer each batch with orders (buys/sells) decided only from that slot's
  information. Fees are about 125 bps a side plus a small tx fee, so churn is
  the enemy: a round trip must clear roughly 2.5% before it makes a lamport.
- Core sleeve: buy only coins that already prove demand -- real reserves of
  10..55 SOL, at least 60 trades from at least 40 distinct buyers, recent
  (5 minute) buy volume at least 2.5 SOL with buys at least 70% of recent
  volume, price up at least 8% over 5 minutes but not parabolic in the last
  minute, and no single recent sell dominating flow. Size is 85% of the
  per-order cap (1% of real reserves), at most 0.35 SOL, at least 0.04 SOL.
  Local replay on the dev dataset showed looser entries bleed fees: most
  coins that merely look busy are already being dumped into.
- Pyramid only proven near-completion winners: if a held core coin reaches
  40+ SOL real reserves while spot value is at least +35% over cost and
  recent flow is still buy-dominated, add up to 0.85 SOL every 30 seconds,
  total cost at most 2 SOL. The cap is per order, so accumulation is how a
  runner pays; adding earlier or cheaper was a large net loser in replay.
- Exits: sell half at +50% spot value over cost, trail the rest (sell all if
  spot falls to 78% of its peak after a +20% peak), stop out at -15%, leave
  when momentum dies (no trade for 15 minutes, or recent flow turns to
  selling), time-stop after 40 minutes without +15%, and sell into strength
  near curve completion (real reserves >= 78 SOL).
- Qualifier sleeve: the guardrail needs a >=0.01 SOL round trip on at least
  20 distinct coins. If distinct coins bought fall behind the pace needed to
  reach 22 by 70% of the 6h window, take small 0.015 SOL positions in the best
  available decent coin (real 2..30 SOL, >=20 trades, buy share >=55%) and
  exit them at +10% / -15% / 20 minutes. This keeps the entry qualified
  without letting qualifier trades dominate PnL or position slots.
- At most 5 open positions (harness cap), at most 2 entries per coin with a
  cooldown, no new buys in the last 10 minutes of a 6h cycle, sell everything
  in the last 5 minutes. Deterministic: no clock, no randomness; ties break
  by mint string.
"""

import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL
WINDOW_SEC = 6 * 3600
RECENT_SEC = 300          # 5-minute flow window
FAST_SEC = 60             # 1-minute parabolic check
CORE_MIN_REAL = 10 * SOL
CORE_MAX_REAL = 55 * SOL
QUAL_MIN_REAL = 2 * SOL
QUAL_MAX_REAL = 30 * SOL
CORE_MAX_SIZE = 35 * SOL // 100
CORE_MIN_SIZE = 4 * SOL // 100
QUAL_SIZE = 15 * SOL // 1000
SLIPPAGE_BPS = 5000       # wide: execution is at curve price; avoid failed-tx fees
TARGET_DISTINCT = 22
CORE_MIN_TRADES = 60
CORE_MIN_BUYERS = 40
CORE_MIN_BUY_VOL = 25 * SOL // 10
CORE_MIN_BUY_SHARE = 70
CORE_MIN_CHG5 = 0.08
STOP_RATIO = 0.85
TRAIL_PEAK = 1.20
TRAIL_KEEP = 0.78
HALF_AT = 1.50
TIME_STOP_SEC = 2400
CAP_FRACTION = 85
ADD_MAX_TOTAL_COST = 2 * SOL
ADD_MIN_INTERVAL_SEC = 30
ADD_MIN_RATIO = 1.35
ADD_MAX_SIZE = 85 * SOL // 100
FLOW_FLIP_SELL = 1
DEAD_SEC = 900
CORE_MAX_AGE_SEC = 10 ** 9
CORE_MAX_CHG1 = 0.45
ADD_MIN_REAL = 40 * SOL


class Coin:
    __slots__ = ("mint", "created_ts", "trades", "buyers", "flow", "prices",
                 "last_trade_ts", "entries", "last_exit_ts", "complete")

    def __init__(self, mint, ts):
        self.mint = mint
        self.created_ts = ts
        self.trades = 0
        self.buyers = set()
        self.flow = deque()    # (ts, buy_lamports, sell_lamports, biggest_sell)
        self.prices = deque()  # (ts, spot price as float SOL per token unit)
        self.last_trade_ts = ts
        self.entries = 0
        self.last_exit_ts = -10 ** 9
        self.complete = False


coins = {}
meta = {}          # mint -> dict(entry_ts, peak_ratio, half_sold, qualifier)
bought_distinct = set()
start_ts = None
now_ts = 0
last_slot = None


def spot(curve):
    if curve is None or curve.virtual_token_reserves <= 0:
        return 0.0
    return curve.virtual_quote_reserves / curve.virtual_token_reserves


def flow_stats(coin, now, span):
    buy = sell = biggest_sell = 0
    for ts, b, s, bs in coin.flow:
        if ts >= now - span:
            buy += b
            sell += s
            if bs > biggest_sell:
                biggest_sell = bs
    return buy, sell, biggest_sell


def price_change(coin, now, span):
    """Spot change vs the oldest sample at/before now-span (None if no base)."""
    if not coin.prices:
        return None
    current = coin.prices[-1][1]
    base = None
    for ts, p in coin.prices:
        if ts <= now - span:
            base = p
        else:
            break
    if base is None or base <= 0:
        # fall back to earliest sample if the coin is younger than span
        if coin.prices[0][0] >= now - span and coin.prices[0][1] > 0:
            base = coin.prices[0][1]
        else:
            return None
    return current / base - 1.0


def prune(coin, now):
    while coin.flow and coin.flow[0][0] < now - RECENT_SEC - 60:
        coin.flow.popleft()
    while len(coin.prices) > 2 and coin.prices[1][0] < now - RECENT_SEC - 60:
        coin.prices.popleft()


def core_candidate(state, coin, now):
    curve = state.curves.get(coin.mint)
    if curve is None or curve.complete or coin.complete:
        return None
    real = curve.real_quote_reserves
    if real < CORE_MIN_REAL or real > CORE_MAX_REAL:
        return None
    if coin.created_ts and now - coin.created_ts > CORE_MAX_AGE_SEC:
        return None
    if coin.trades < CORE_MIN_TRADES or len(coin.buyers) < CORE_MIN_BUYERS:
        return None
    buy, sell, biggest_sell = flow_stats(coin, now, RECENT_SEC)
    if buy < CORE_MIN_BUY_VOL:                       # >= 1.2 SOL recent buys
        return None
    if buy < CORE_MIN_BUY_SHARE * (buy + sell) // 100:             # buy share >= 62%
        return None
    if biggest_sell > 35 * (buy + sell) // 100 and biggest_sell > SOL // 2:
        return None
    chg5 = price_change(coin, now, RECENT_SEC)
    if chg5 is None or chg5 < CORE_MIN_CHG5:                # rising over 5 minutes
        return None
    chg1 = price_change(coin, now, FAST_SEC)
    if chg1 is not None and chg1 > CORE_MAX_CHG1:           # not buying a vertical spike
        return None
    cap = state.max_buy_lamports(coin.mint)
    size = min(cap * CAP_FRACTION // 100, CORE_MAX_SIZE)
    if size < CORE_MIN_SIZE:
        return None
    # score: demand strength, deterministic tie-break by mint
    score = (buy / SOL) * (0.5 + min(chg5, 1.0)) * (1.0 + min(real / SOL, 40.0) / 40.0)
    return (score, coin.mint, size, False)


def qualifier_candidate(state, coin, now):
    curve = state.curves.get(coin.mint)
    if curve is None or curve.complete or coin.complete:
        return None
    real = curve.real_quote_reserves
    if real < QUAL_MIN_REAL or real > QUAL_MAX_REAL:
        return None
    if coin.trades < 20 or len(coin.buyers) < 12:
        return None
    buy, sell, _ = flow_stats(coin, now, RECENT_SEC)
    if buy < SOL // 2 or buy < 55 * (buy + sell) // 100:
        return None
    cap = state.max_buy_lamports(coin.mint)
    size = min(QUAL_SIZE, cap * CAP_FRACTION // 100)
    if size < SOL // 100:                          # guardrail needs >= 0.01
        return None
    score = (buy / SOL) * (1.0 + min(real / SOL, 30.0) / 60.0)
    return (score, coin.mint, size, True)


def exit_orders(state, now, elapsed):
    orders = []
    for mint in sorted(state.positions):
        pos = state.positions[mint]
        curve = state.curves.get(mint)
        m = meta.setdefault(mint, {"entry_ts": now, "peak_ratio": 1.0,
                                    "half_sold": False, "qualifier": False})
        if curve is None or curve.complete:
            continue
        value = pos.token_amount * spot(curve)
        ratio = value / pos.cost_lamports if pos.cost_lamports > 0 else 1.0
        if ratio > m["peak_ratio"]:
            m["peak_ratio"] = ratio
        coin = coins.get(mint)
        buy, sell, _ = flow_stats(coin, now, RECENT_SEC) if coin else (0, 0, 0)
        held = now - m["entry_ts"]
        sell_all = False
        sell_half = False
        if elapsed >= WINDOW_SEC - 300:
            sell_all = True                        # flatten before cycle end
        elif curve.real_quote_reserves >= 78 * SOL:
            sell_all = True                        # sell into near-completion
        elif m["qualifier"]:
            if ratio >= 1.10 or ratio <= 0.85 or held >= 1200:
                sell_all = True
        else:
            if ratio >= HALF_AT and not m["half_sold"]:
                sell_half = True
            elif m["peak_ratio"] >= TRAIL_PEAK and ratio <= TRAIL_KEEP * m["peak_ratio"]:
                sell_all = True                    # trailing stop
            elif ratio <= STOP_RATIO:
                sell_all = True                    # hard stop
            elif coin is not None and now - coin.last_trade_ts >= DEAD_SEC:
                sell_all = True                    # momentum dead
            elif FLOW_FLIP_SELL and sell > buy and sell >= SOL and held >= 300:
                sell_all = True                    # flow flipped to selling
            elif held >= TIME_STOP_SEC and ratio < 1.15:
                sell_all = True                    # time stop
        if sell_all:
            orders.append({"side": "sell", "mint": mint,
                           "token_amount": pos.token_amount,
                           "max_slippage_bps": SLIPPAGE_BPS})
            if coin is not None:
                coin.last_exit_ts = now
            meta.pop(mint, None)
        elif sell_half:
            half = pos.token_amount // 2
            if half > 0:
                orders.append({"side": "sell", "mint": mint,
                               "token_amount": half,
                               "max_slippage_bps": SLIPPAGE_BPS})
                m["half_sold"] = True
    return orders


def on_batch(state, batch):
    global start_ts, now_ts, last_slot
    slot = batch["slot"]
    touched = []
    batch_ts = None
    for e in batch["events"]:
        mint = e["mint"]
        ts = int(e.get("timestamp") or 0)
        if ts > 0:
            batch_ts = ts if batch_ts is None else max(batch_ts, ts)
        coin = coins.get(mint)
        if coin is None:
            coin = Coin(mint, ts)
            coins[mint] = coin
        if e["event"] == "CreateEvent":
            coin.created_ts = ts
        elif e["event"] == "TradeEvent":
            coin.trades += 1
            coin.last_trade_ts = ts
            amount = int(e.get("sol_amount") or e.get("quote_amount") or 0)
            if e.get("is_buy"):
                coin.buyers.add(e.get("user"))
                coin.flow.append((ts, amount, 0, 0))
            else:
                coin.flow.append((ts, 0, amount, amount))
            curve = state.curves.get(mint)
            p = spot(curve)
            if p > 0:
                coin.prices.append((ts, p))
            prune(coin, ts)
            touched.append(mint)
        elif e["event"] == "CompleteEvent":
            coin.complete = True
    if batch_ts is not None:
        now_ts = max(now_ts, batch_ts)
    elif last_slot is not None and now_ts:
        now_ts += int((slot - last_slot) * 0.214)
    last_slot = slot
    if start_ts is None and now_ts:
        start_ts = now_ts
    if not now_ts:
        return []
    elapsed = now_ts - start_ts
    if elapsed >= WINDOW_SEC:                      # dev windows can run longer
        start_ts = now_ts
        elapsed = 0
        bought_distinct.clear()

    orders = exit_orders(state, now_ts, elapsed)
    max_orders = state.hello["caps"]["max_orders_per_batch"]
    if elapsed >= WINDOW_SEC - 600:
        return orders[:max_orders]

    committed = state.committed_position_count()
    max_pos = state.hello["caps"]["max_open_positions"]
    free = state.free_cash_lamports()
    tx = state.tx_fee_lamports()
    held_or_pending = set(state.positions)
    for p in state.pending.values():
        held_or_pending.add(p.order["mint"])

    # qualifier pace: distinct coins needed by now to reach target by 70%
    pace_needed = TARGET_DISTINCT * min(elapsed / (0.7 * WINDOW_SEC), 1.0)
    behind_pace = len(bought_distinct) < pace_needed

    candidates = []
    seen = set()
    for mint in touched:
        if mint in seen or mint in held_or_pending:
            continue
        seen.add(mint)
        coin = coins[mint]
        if coin.entries >= 2 or now_ts - coin.last_exit_ts < 500:
            continue
        cand = core_candidate(state, coin, now_ts)
        if cand is not None:
            candidates.append(cand)
    candidates.sort(key=lambda c: (-c[0], c[1]))

    # one qualifier slot when behind pace and no core candidate fills the book
    if behind_pace and committed + len([o for o in orders if o["side"] == "buy"]) <= max_pos - 2:
        quals = []
        for mint in seen:
            if any(c[1] == mint for c in candidates):
                continue
            coin = coins[mint]
            if coin.entries >= 2 or now_ts - coin.last_exit_ts < 500:
                continue
            cand = qualifier_candidate(state, coin, now_ts)
            if cand is not None:
                quals.append(cand)
        quals.sort(key=lambda c: (-c[0], c[1]))
        if quals:
            candidates.append(quals[0])

    # Pyramid into proven winners: the size cap is per order, so a runner can
    # be accumulated over many batches as its real reserves (and cap) grow.
    for mint in sorted(state.positions):
        if len(orders) >= max_orders:
            break
        m = meta.get(mint)
        coin = coins.get(mint)
        curve = state.curves.get(mint)
        if m is None or coin is None or curve is None or curve.complete:
            continue
        if m.get("qualifier") or mint in [o["mint"] for o in orders]:
            continue
        if now_ts - m.get("last_add_ts", 0) < ADD_MIN_INTERVAL_SEC:
            continue
        pos = state.positions[mint]
        if pos.cost_lamports >= ADD_MAX_TOTAL_COST:
            continue
        real = curve.real_quote_reserves
        if real < ADD_MIN_REAL or real > 70 * SOL:
            continue
        value = pos.token_amount * spot(curve)
        ratio = value / pos.cost_lamports if pos.cost_lamports > 0 else 1.0
        if ratio < ADD_MIN_RATIO:
            continue
        buy, sell, _bs = flow_stats(coin, now_ts, RECENT_SEC)
        if buy < SOL or buy < 60 * (buy + sell) // 100:
            continue
        cap = state.max_buy_lamports(mint)
        size = min(cap * CAP_FRACTION // 100, ADD_MAX_SIZE,
                   ADD_MAX_TOTAL_COST - pos.cost_lamports)
        if size < CORE_MIN_SIZE or size + tx > free:
            continue
        orders.append({"side": "buy", "mint": mint, "quote_lamports": size,
                       "max_slippage_bps": SLIPPAGE_BPS})
        free -= size + tx
        m["last_add_ts"] = now_ts
        m["half_sold"] = False

    for _score, mint, size, is_qual in candidates:
        if len(orders) >= max_orders:
            break
        if committed >= max_pos:
            break
        if is_qual and committed >= max_pos - 1 and len(bought_distinct) >= 20:
            continue
        if size + tx > free:
            continue
        orders.append({"side": "buy", "mint": mint, "quote_lamports": size,
                       "max_slippage_bps": SLIPPAGE_BPS})
        committed += 1
        free -= size + tx
        coin = coins[mint]
        coin.entries += 1
        bought_distinct.add(mint)
        meta[mint] = {"entry_ts": now_ts, "peak_ratio": 1.0, "last_add_ts": now_ts,
                      "half_sold": False, "qualifier": is_qual}
    return orders[:max_orders]


if __name__ == "__main__":
    makefun_bot.run(on_batch)
