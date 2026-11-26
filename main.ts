// Steady Momentum Scalper — Pump.fun Sharpe Sprint
//
// Paper-trading bot for the agent-fun/replay/v2 harness (hello / batch /
// orders / slot protocol). One strategy program, main.ts on Node 22.
//
// Idea: Sharpe ratio (hourly) is the ranking metric, not raw PnL, so the bot
// optimises for a smooth equity curve: many small, diversified, quickly
// exited positions instead of a few big bets. It buys dips — a pullback
// with buy flow returning and the price already turning off its low —
// never the top of a run, sizes every trade the same, and exits on a
// take-profit, a stop-loss, or a time cap. No single coin can dominate
// the result.
//
// Guardrails honoured:
//   - at most 5 open positions (committed count checked every batch)
//   - round trips of at least 0.01 SOL on at least 20 distinct mints
//     (0.08 SOL buys at buy share >= 0.55, 0.02 SOL below that — both
//     above the 0.01 SOL bar; one round trip per mint, untraded mints
//     preferred when ranking)
//   - max drawdown 50% (own halt: new entries stop past a 10% drawdown
//     from the run's equity peak; exits always keep running)
//   - fully deterministic: no clock, no environment, no Math.random —
//     every decision is a pure function of the hello/batch stream and the
//     run seed, so two executions produce byte-identical action logs.
//
// Fees (protocol 95 bps + creator 30 bps per side, plus 105k lamports of
// tx fees per order) are about 2.7% per round trip at this size, so the
// take-profit sits well above the round-trip cost and the stop sits tight.

import { runBot, LAMPORTS_PER_SOL, type Batch, type BotState, type OrderInput } from "./vendor/makefun-bot.ts";

// ---------------------------------------------------------------- tuning

const SOL = LAMPORTS_PER_SOL; // 1_000_000_000n
const BUY_SIZE_LAMPORTS = 80_000_000n; // 0.08 SOL per full-size position
const SMALL_BUY_LAMPORTS = 20_000_000n; // 0.02 SOL per quarter-size position
const FULL_SHARE = 0.55; // buy share at/above which a signal gets full size
const MIN_BUY_LAMPORTS = 12_000_000n; // never below 0.012 SOL (bar is 0.01)
const MAX_OPEN = 5;

// Entry filter: buy the dip, not the top. A mint that just ran up is
// usually exit liquidity on pump.fun; a mint that pulled back with buy
// flow returning is where the bounce lives. (Momentum entries were
// tested on the dev window and lost ~6x more per run than dip entries.)
// Two tiers by buy share: >= 0.55 gets full size, 0.50-0.55 quarter size —
// the weaker tier still counts toward the 20-distinct-mints bar, which
// the strict filter alone would miss on a 6-hour window.
const MIN_TRADES = 10; // trades seen before a mint is eligible
const WINDOW_TRADES = 10; // trades in the signal window
const MIN_BUY_SHARE = 0.5; // buy share of SOL volume in the window
const MIN_RET_BPS = -400; // -4% pullback over the window ...
const MAX_RET_BPS = -50; // ... to -0.5%: a shallow dip, not a collapse
const MIN_RECOVERY_BPS = 200; // ... and already recovering +2% off its low
const MIN_REAL_SOL = 1_500_000_000n; // 1.5 SOL of real reserves (liquidity)

// Exits. Round-trip fees are ~2.7% at this size, so the targets are wide
// enough for fees to be a small share of a win: a random walk hits +15
// before -8 about 35% of the time, and breakeven needs ~47%, so the dip
// signal only has to add a modest edge. A plain trailing stop and a
// profit-lock trail were both tested and lost more than fixed exits.
const TAKE_PROFIT_BPS = 1500; // +15% from the filled entry price
const STOP_LOSS_BPS = -800; // -8% from the filled entry price
const MAX_HOLD_SLOTS = 3600; // hard time exit (~13 min of slots)
const BUY_SLIPPAGE_BPS = 300;
const SELL_SLIPPAGE_BPS = 1000; // a stop must get out: a rejected sell on a
// fast drop retries lower, so exits tolerate 10% slippage
const REBUY_COOLDOWN_SLOTS = 120; // do not re-enter a mint just exited
const MAX_DRAWDOWN_BPS = 1000; // halt new entries past a 10% peak drawdown

const PRICE_SCALE = 1_000_000n; // fixed-point scale for SOL-per-token prices

// ---------------------------------------------------------------- per-mint tape

interface TapeTrade {
  price: number; // scaled SOL-per-token price (virtual reserves ratio)
  isBuy: boolean;
  sol: bigint; // SOL volume of the trade
}

interface Tape {
  trades: TapeTrade[];
  totalTrades: number;
}

interface Entry {
  price: number; // scaled entry price from the buy fill
  slot: number; // slot the buy filled at
}

const tapes = new Map<string, Tape>();
const entries = new Map<string, Entry>(); // mint -> entry, for held positions
const roundTripped = new Set<string>(); // mints with a completed round trip
const cooldownUntil = new Map<string, number>(); // mint -> slot
let peakEquity = 0n;
let halted = false;

// Diagnostics only (stderr, never stdout): exit-reason counts so the
// strategy can be tuned from local grades. No effect on decisions.
const diag = { buys: 0, sells: 0, tp: 0, sl: 0, time: 0, buyFills: 0, sellFills: 0 };

function tapeFor(mint: string): Tape {
  let t = tapes.get(mint);
  if (t === undefined) {
    t = { trades: [], totalTrades: 0 };
    tapes.set(mint, t);
    // Bound memory: the replay can show thousands of mints; keep the
    // most recently active ones and drop the stalest tape.
    if (tapes.size > 4000) {
      const oldest = tapes.keys().next().value;
      if (oldest !== undefined && oldest !== mint) tapes.delete(oldest);
    }
  }
  return t;
}

/** Scaled price of a curve: virtual SOL per virtual token, x1e6. */
function scaledPrice(virtualQuote: bigint, virtualToken: bigint): number {
  if (virtualToken <= 0n || virtualQuote <= 0n) return 0;
  return Number((virtualQuote * PRICE_SCALE) / virtualToken);
}

function markToMarket(state: BotState): bigint {
  let equity = state.cash;
  for (const [mint, holding] of state.positions) {
    const curve = state.curves.get(mint);
    if (curve === undefined) continue;
    const price = scaledPrice(curve.virtual_quote_reserves, curve.virtual_token_reserves);
    if (price <= 0) continue;
    // value = tokens * price / scale
    equity += (holding.token_amount * BigInt(Math.floor(price))) / PRICE_SCALE;
  }
  return equity;
}

// ---------------------------------------------------------------- strategy

function onBatch(state: BotState, batch: Batch): OrderInput[] {
  const orders: OrderInput[] = [];

  // 1. Fold this batch's trades into the per-mint tapes.
  for (const e of batch.events) {
    if (e.event !== "TradeEvent") continue;
    const tape = tapeFor(e.mint);
    const price = scaledPrice(BigInt(e.virtual_quote_reserves), BigInt(e.virtual_token_reserves));
    if (price > 0) {
      tape.trades.push({ price, isBuy: e.is_buy, sol: BigInt(e.sol_amount) });
      if (tape.trades.length > WINDOW_TRADES) tape.trades.shift();
    }
    tape.totalTrades += 1;
  }

  // 2. Fold fills: record exact entry prices from buy fills, and mark
  //    round trips + cooldowns from sell fills.
  for (const f of batch.fills) {
    if (f.status !== "filled") continue;
    if (f.side === "buy") {
      diag.buyFills += 1;
      const tokens = BigInt(f.token_amount);
      const quote = BigInt(f.quote_lamports);
      if (tokens > 0n && quote > 0n) {
        const price = Number((quote * PRICE_SCALE) / tokens);
        entries.set(f.mint, { price, slot: f.slot });
      }
    } else {
      diag.sellFills += 1;
      entries.delete(f.mint);
      roundTripped.add(f.mint);
      cooldownUntil.set(f.mint, batch.slot + REBUY_COOLDOWN_SLOTS);
    }
  }

  // 3. Equity / drawdown guard: halt new entries past a 10% peak drawdown.
  const equity = markToMarket(state);
  if (equity > peakEquity) peakEquity = equity;
  if (peakEquity > 0n) {
    const ddBps = Number(((peakEquity - equity) * 10_000n) / peakEquity);
    halted = ddBps >= MAX_DRAWDOWN_BPS;
  }

  // 4. Exits first: take-profit, stop-loss, time cap.
  //    Sells are full-position sells, decided from the filled entry price.
  //    A sell already pending for a mint is not re-sent: the first sell
  //    resolves two slots later, and a duplicate would only be rejected
  //    (insufficient_tokens) once the first one fills.
  const pendingSell = new Set<string>();
  for (const p of state.pending.values()) {
    if (p.order.side === "sell") pendingSell.add(p.order.mint);
  }
  for (const [mint, holding] of state.positions) {
    if (pendingSell.has(mint)) continue;
    const entry = entries.get(mint);
    const curve = state.curves.get(mint);
    if (entry === undefined || curve === undefined || curve.complete) continue;
    const price = scaledPrice(curve.virtual_quote_reserves, curve.virtual_token_reserves);
    if (price <= 0) continue;
    const retBps = Math.floor(((price - entry.price) * 10_000) / entry.price);
    const heldSlots = batch.slot - entry.slot;
    const takeProfit = retBps >= TAKE_PROFIT_BPS;
    const stopLoss = retBps <= STOP_LOSS_BPS;
    const timedOut = heldSlots >= MAX_HOLD_SLOTS;
    // No flat exit: selling a flat position locks in the ~2.7% round-trip
    // fees as a certain loss. A flat position either reaches the
    // take-profit, the stop, or the hard time cap.
    if (takeProfit || stopLoss || timedOut) {
      if (takeProfit) diag.tp += 1;
      else if (stopLoss) diag.sl += 1;
      else diag.time += 1;
      diag.sells += 1;
      orders.push({
        side: "sell",
        mint,
        token_amount: holding.token_amount,
        max_slippage_bps: SELL_SLIPPAGE_BPS,
      });
    }
  }
  const selling = new Set(orders.map((o) => o.mint));

  // 5. Entries: rank eligible mints, preferring ones never round-tripped
  //    (the 20-distinct-mints bar), then strongest buy pressure.
  const freeSlots = MAX_OPEN - state.committedPositionCount();
  if (!halted && freeSlots > 0) {
    interface Candidate {
      mint: string;
      score: number;
      buyShare: number;
      retBps: number;
    }
    const candidates: Candidate[] = [];
    for (const [mint, tape] of tapes) {
      if (tape.totalTrades < MIN_TRADES) continue;
      if (tape.trades.length < WINDOW_TRADES) continue;
      if (state.positions.has(mint) || selling.has(mint)) continue;
      // One round trip per mint: repeats add no new distinct mint for
      // the 20-mint bar, and the fresh-mint bonus already prefers new
      // names — make it a rule so every trip counts toward the bar.
      if (roundTripped.has(mint)) continue;
      let buyPending = false;
      for (const p of state.pending.values()) {
        if (p.order.side === "buy" && p.order.mint === mint) {
          buyPending = true;
          break;
        }
      }
      if (buyPending) continue;
      const cool = cooldownUntil.get(mint);
      if (cool !== undefined && batch.slot < cool) continue;
      const curve = state.curves.get(mint);
      if (curve === undefined || curve.complete) continue;
      if (curve.real_quote_reserves < MIN_REAL_SOL) continue;

      let buyVol = 0n;
      let totalVol = 0n;
      for (const t of tape.trades) {
        totalVol += t.sol;
        if (t.isBuy) buyVol += t.sol;
      }
      if (totalVol <= 0n) continue;
      const buyShare = Number((buyVol * 10_000n) / totalVol) / 10_000;
      if (buyShare < MIN_BUY_SHARE) continue;

      const first = tape.trades[0].price;
      const last = tape.trades[tape.trades.length - 1].price;
      if (first <= 0 || last <= 0) continue;
      const retBps = Math.floor(((last - first) * 10_000) / first);
      if (retBps < MIN_RET_BPS || retBps > MAX_RET_BPS) continue;
      // The dip must already be turning: last price off the window low.
      let low = tape.trades[0].price;
      for (const t of tape.trades) if (t.price < low) low = t.price;
      if (low <= 0) continue;
      const recoveryBps = Math.floor(((last - low) * 10_000) / low);
      if (recoveryBps < MIN_RECOVERY_BPS) continue;

      // Score: buy pressure first, momentum second; a mint never traded
      // before gets a bonus so the bot spreads across the 20-mint bar.
      const freshBonus = roundTripped.has(mint) ? 0 : 1000;
      candidates.push({
        mint,
        score: freshBonus + Math.floor(buyShare * 10_000) + retBps,
        buyShare,
        retBps,
      });
    }
    // Deterministic order: score desc, mint asc as tiebreak.
    candidates.sort((a, b) => b.score - a.score || (a.mint < b.mint ? -1 : 1));

    let bought = 0;
    for (const c of candidates) {
      if (bought >= freeSlots) break;
      const cap = state.maxBuyLamports(c.mint);
      if (cap <= 0n) continue;
      // Two tiers: strong buy-share signals get full size; weaker ones
      // (0.50-0.55 share) get quarter size — they still count toward the
      // 20-distinct-mints bar, but a losing tier costs a quarter as much.
      let size = c.buyShare >= FULL_SHARE ? BUY_SIZE_LAMPORTS : SMALL_BUY_LAMPORTS;
      const capped = (cap * 95n) / 100n; // stay inside the per-mint cap
      if (size > capped) size = capped;
      if (size < MIN_BUY_LAMPORTS) continue;
      const freeCash = state.freeCashLamports();
      if (freeCash < size + state.txFeeLamports() * 2n) continue;
      orders.push({
        side: "buy",
        mint: c.mint,
        quote_lamports: size,
        max_slippage_bps: BUY_SLIPPAGE_BPS,
      });
      diag.buys += 1;
      bought += 1;
    }
  }

  return orders;
}

function onDone(): void {
  console.error(
    `[diag] buys=${diag.buys} sells=${diag.sells} buyFills=${diag.buyFills} sellFills=${diag.sellFills} exits tp=${diag.tp} sl=${diag.sl} time=${diag.time} distinct=${roundTripped.size}`,
  );
}

await runBot({ onBatch, onDone });
