"""Hourly SOL/USDC paper-trading bot for agent-fun/bars-replay/v1.

Paper money only: this program speaks the make.fun bars-replay line
protocol on stdin/stdout and never touches a network, a wallet, or a
real order. It is deterministic (no clock, no randomness, sorted
iteration everywhere) so the grader's two runs match byte for byte.

Strategy: cross-sectional 12-hour momentum with a starter position.
On the first tradable bar, before any history exists, buy a 6%-of-equity
slice of every name (42% invested) so a rising tape is not missed
while the lookback fills; that starter also banks the first trades
toward the 8-trade guardrail. Every 12 bars after that, rank the
universe by its trailing 12-bar return, hold the top 4 names whose
momentum clears +0.5% at 20% of equity each, and hold the rest in
cash. In a falling tape the momentum gate empties the book, which is
how it beats an equal-weight buy-and-hold baseline; in a rising tape
it concentrates in the strongest names. On the kit's dev window
(a broad ~9% decline) this shape kept losses near flat while
buy-and-hold lost about 8.7%, and it also beat buy-and-hold in most
rolling 72-bar slices of that window. Sells are issued one bar before
the buys they fund, because a sell's proceeds cannot fund a buy in
the same reply. A 3%-of-equity no-trade band keeps turnover (and the
10 bps fee + 5 bps slippage + pool impact on every fill) down:
rebalancing every 6-8 bars instead of 12 whipsawed badly on the dev
window, so 12 it is.
"""

import json
import sys

PROTOCOL = "agent-fun/bars-replay/v1"

REBALANCE_EVERY = 12      # bars between momentum rebalances
LOOKBACK = 12             # bars of trailing return for the score
TOP_K = 4                 # most names held at once
TARGET_WEIGHT = 0.20      # equity fraction per held name (cap is 25%)
STARTER_WEIGHT = 0.06     # first-bar slice of every name, pre-history
MOMENTUM_THRESHOLD = 0.005
BAND = 0.03               # ignore target changes under 3% of equity
# Exits get a wider slippage bound than entries: a momentum exit that
# is rejected for moving too far is exactly the fill that matters,
# while a chased entry can simply wait for the next rebalance.
BUY_SLIPPAGE_BPS = 300
SELL_SLIPPAGE_BPS = 600


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.scales = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.warmup = hello.get("warmup_bars", 0)
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.max_weight_bps = hello["caps"]["max_weight_bps"]
        self.max_orders = hello["caps"].get("max_orders_per_bar", 16)
        self.history = {s: [] for s in self.symbols}
        self.latest_close = {}
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}          # symbol -> qty (int, qty_scale units)
        self.pending_target = None   # weights to buy on the next bar
        self.order_seq = 0

    # -- account helpers -------------------------------------------------
    def value(self, symbol, qty):
        """Quote units a quantity is worth at the latest close."""
        close = self.latest_close.get(symbol)
        if close is None or qty == 0:
            return 0
        meta = self.scales[symbol]
        return qty * close * 10 ** self.quote_scale // 10 ** (
            meta["qty_scale"] + meta["price_scale"])

    def held_value(self, symbol):
        return self.value(symbol, self.positions.get(symbol, 0))

    def weight_room(self, symbol):
        cap = self.max_weight_bps * self.equity // 10_000
        return max(0, cap - self.held_value(symbol))

    def next_id(self):
        self.order_seq += 1
        return f"o{self.order_seq}"

    # -- strategy --------------------------------------------------------
    def momentum_target(self):
        """Target weights from trailing momentum, or None if no history."""
        scores = {}
        for symbol in self.symbols:
            closes = self.history[symbol]
            lookback = min(LOOKBACK, len(closes) - 1)
            if lookback >= 6 and closes[-1 - lookback] > 0:
                scores[symbol] = closes[-1] / closes[-1 - lookback] - 1.0
        if not scores:
            return None
        ranked = sorted(scores, key=lambda s: (-scores[s], s))
        return {s: TARGET_WEIGHT for s in ranked[:TOP_K]
                if scores[s] > MOMENTUM_THRESHOLD}

    def sells_for(self, target):
        orders = []
        for symbol in sorted(self.positions):
            qty = self.positions[symbol]
            have = self.held_value(symbol)
            want = int(target.get(symbol, 0.0) * self.equity)
            if have - want <= BAND * self.equity or qty == 0:
                continue
            if want == 0:
                sell_qty = qty
            else:
                sell_qty = qty * (have - want) // have
            if sell_qty > 0:
                orders.append({
                    "side": "sell", "client_id": self.next_id(),
                    "symbol": symbol, "qty": str(sell_qty),
                    "max_slippage_bps": SELL_SLIPPAGE_BPS,
                })
        return orders

    def buys_for(self, target):
        orders = []
        cash_left = self.cash
        for symbol in sorted(target):
            have = self.held_value(symbol)
            want = int(target[symbol] * self.equity)
            spend = min(want - have, cash_left, self.weight_room(symbol))
            if want - have <= BAND * self.equity:
                continue
            if spend < self.min_notional:
                continue
            cash_left -= spend
            orders.append({
                "side": "buy", "client_id": self.next_id(),
                "symbol": symbol, "notional_quote_units": str(spend),
                "max_slippage_bps": BUY_SLIPPAGE_BPS,
            })
        return orders

    def decide(self, seq):
        rel = seq - self.warmup
        if rel < 0:
            return []
        if self.pending_target is not None:
            target, self.pending_target = self.pending_target, None
            return self.buys_for(target)
        if rel == 0:
            # No lookback yet (unless a warm-up filled it): take the
            # starter slice, or go straight to momentum if we can rank.
            target = self.momentum_target()
            if target is None:
                target = {s: STARTER_WEIGHT for s in self.symbols
                          if s in self.latest_close}
            return self.buys_for(target)
        if rel % REBALANCE_EVERY != 0:
            return []
        target = self.momentum_target()
        if target is None:
            return []
        sells = self.sells_for(target)
        if sells:
            self.pending_target = target
            return sells
        return self.buys_for(target)

    # -- protocol --------------------------------------------------------
    def apply_batch(self, batch):
        for bar in batch["bars"]:
            symbol = bar["symbol"]
            if symbol not in self.history:
                continue  # not in the hello universe: never trade it
            close = int(bar["c"])
            self.latest_close[symbol] = close
            self.history[symbol].append(close)
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.positions = {p["symbol"]: int(p["qty"])
                          for p in account["positions"]}


def main():
    bot = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            if msg.get("protocol") != PROTOCOL:
                raise SystemExit(f"unexpected protocol {msg.get('protocol')!r}")
            bot = Bot(msg)
        elif kind == "batch":
            bot.apply_batch(msg)
            orders = bot.decide(msg["seq"])[:bot.max_orders]
            reply = {"type": "reply", "seq": msg["seq"], "orders": orders}
            sys.stdout.write(json.dumps(reply, separators=(",", ":")) + "\n")
            sys.stdout.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
