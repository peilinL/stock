#!/usr/bin/env python3
"""
Paper day-trading starter.

This program is intentionally paper-only. It can backtest against intraday CSV
data or generated demo bars, and it can replay bars as a paper-trading session.
It does not place live broker orders.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, time as clock_time, timedelta, timezone
from pathlib import Path
from typing import Iterable, Literal
from zoneinfo import ZoneInfo


Action = Literal["BUY", "SELL", "HOLD"]
OrderSide = Literal["BUY", "SELL"]
MARKET_TIMEZONE = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class Bar:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int


@dataclass(frozen=True)
class Signal:
    action: Action
    reason: str


@dataclass
class Order:
    side: OrderSide
    quantity: int
    reason: str
    submitted_at: datetime


@dataclass
class Fill:
    timestamp: datetime
    side: OrderSide
    quantity: int
    price: float
    reason: str
    cash_after: float
    position_after: int


@dataclass
class Position:
    quantity: int = 0
    avg_price: float = 0.0
    stop_price: float | None = None
    target_price: float | None = None

    @property
    def is_open(self) -> bool:
        return self.quantity != 0


@dataclass
class RiskConfig:
    starting_cash: float = 25_000.0
    risk_per_trade_pct: float = 0.005
    max_position_value_pct: float = 0.25
    stop_loss_pct: float = 0.004
    take_profit_pct: float = 0.008
    max_daily_loss_pct: float = 0.015
    commission_per_share: float = 0.0
    min_cash_buffer: float = 100.0


@dataclass
class StrategyConfig:
    fast_ema: int = 9
    slow_ema: int = 21
    rsi_period: int = 14
    min_rsi: float = 50.0
    max_rsi: float = 72.0
    trade_start: clock_time = clock_time(9, 45)
    trade_end: clock_time = clock_time(15, 45)


@dataclass
class Performance:
    starting_cash: float
    ending_equity: float
    pnl: float
    return_pct: float
    trades: int
    wins: int
    losses: int
    win_rate_pct: float
    max_drawdown_pct: float


class IndicatorState:
    """Rolling EMA, RSI, and session VWAP values."""

    def __init__(self, config: StrategyConfig) -> None:
        self.config = config
        self.fast_ema: float | None = None
        self.slow_ema: float | None = None
        self.prev_close: float | None = None
        self.gains: deque[float] = deque(maxlen=config.rsi_period)
        self.losses: deque[float] = deque(maxlen=config.rsi_period)
        self.rsi: float | None = None
        self.vwap: float | None = None
        self._vwap_price_volume = 0.0
        self._vwap_volume = 0
        self._session_date = None

    def update(self, bar: Bar) -> None:
        if self._session_date != bar.timestamp.date():
            self._session_date = bar.timestamp.date()
            self._vwap_price_volume = 0.0
            self._vwap_volume = 0

        self.fast_ema = self._ema(bar.close, self.fast_ema, self.config.fast_ema)
        self.slow_ema = self._ema(bar.close, self.slow_ema, self.config.slow_ema)

        typical_price = (bar.high + bar.low + bar.close) / 3
        self._vwap_price_volume += typical_price * bar.volume
        self._vwap_volume += bar.volume
        self.vwap = self._vwap_price_volume / self._vwap_volume if self._vwap_volume else None

        if self.prev_close is not None:
            change = bar.close - self.prev_close
            self.gains.append(max(change, 0.0))
            self.losses.append(abs(min(change, 0.0)))
            if len(self.gains) == self.config.rsi_period:
                avg_gain = sum(self.gains) / self.config.rsi_period
                avg_loss = sum(self.losses) / self.config.rsi_period
                if avg_loss == 0:
                    self.rsi = 100.0
                else:
                    rs = avg_gain / avg_loss
                    self.rsi = 100 - (100 / (1 + rs))

        self.prev_close = bar.close

    @staticmethod
    def _ema(price: float, previous: float | None, period: int) -> float:
        if previous is None:
            return price
        multiplier = 2 / (period + 1)
        return price * multiplier + previous * (1 - multiplier)


class MomentumVwapStrategy:
    """Long-only intraday momentum strategy with trend, VWAP, and RSI filters."""

    def __init__(self, config: StrategyConfig) -> None:
        self.config = config
        self.indicators = IndicatorState(config)
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None

    def on_bar(self, bar: Bar, position: Position, trading_halted: bool) -> Signal:
        self.indicators.update(bar)
        now = bar.timestamp.time()

        if trading_halted:
            return Signal("HOLD", "daily loss limit reached")

        if now < self.config.trade_start:
            return Signal("HOLD", "waiting for trade window")

        if now >= self.config.trade_end:
            if position.is_open:
                return Signal("SELL", "end-of-day flatten")
            return Signal("HOLD", "outside trade window")

        fast = self.indicators.fast_ema
        slow = self.indicators.slow_ema
        vwap = self.indicators.vwap
        rsi = self.indicators.rsi

        if fast is None or slow is None or vwap is None or rsi is None:
            return Signal("HOLD", "warming up indicators")

        crossed_up = (
            self._previous_fast is not None
            and self._previous_slow is not None
            and self._previous_fast <= self._previous_slow
            and fast > slow
        )
        crossed_down = (
            self._previous_fast is not None
            and self._previous_slow is not None
            and self._previous_fast >= self._previous_slow
            and fast < slow
        )

        self._previous_fast = fast
        self._previous_slow = slow

        if position.is_open:
            if crossed_down:
                return Signal("SELL", "fast EMA crossed below slow EMA")
            if bar.close < vwap:
                return Signal("SELL", "price closed below VWAP")
            if rsi > 80:
                return Signal("SELL", "RSI overextended")
            return Signal("HOLD", "holding open position")

        rsi_ok = self.config.min_rsi <= rsi <= self.config.max_rsi
        if crossed_up and bar.close > vwap and rsi_ok:
            return Signal("BUY", "fast EMA crossed up with price above VWAP")

        return Signal("HOLD", "no setup")


class PaperBroker:
    def __init__(self, risk: RiskConfig) -> None:
        self.risk = risk
        self.cash = risk.starting_cash
        self.position = Position()
        self.fills: list[Fill] = []
        self.pending_order: Order | None = None
        self.realized_pnl = 0.0
        self._day_start_equity = risk.starting_cash
        self._current_day = None
        self._halted_today = False

    def on_new_bar(self, bar: Bar) -> None:
        if self._current_day != bar.timestamp.date():
            self._current_day = bar.timestamp.date()
            self._day_start_equity = self.equity(bar.open)
            self._halted_today = False

    def equity(self, mark_price: float) -> float:
        return self.cash + self.position.quantity * mark_price

    def daily_loss_limit_hit(self, mark_price: float) -> bool:
        if self._halted_today:
            return True
        max_loss = self._day_start_equity * self.risk.max_daily_loss_pct
        if self.equity(mark_price) <= self._day_start_equity - max_loss:
            self._halted_today = True
        return self._halted_today

    def submit_market_order(self, order: Order) -> bool:
        if order.quantity <= 0:
            return False
        self.pending_order = order
        return True

    def fill_pending_at_open(self, bar: Bar) -> Fill | None:
        if self.pending_order is None:
            return None
        order = self.pending_order
        self.pending_order = None
        return self._fill(order.side, order.quantity, bar.open, bar.timestamp, order.reason)

    def check_protective_exits(self, bar: Bar) -> Fill | None:
        if not self.position.is_open:
            return None
        stop = self.position.stop_price
        target = self.position.target_price
        if stop is not None and bar.low <= stop:
            self.pending_order = None
            return self._fill("SELL", self.position.quantity, stop, bar.timestamp, "stop loss")
        if target is not None and bar.high >= target:
            self.pending_order = None
            return self._fill("SELL", self.position.quantity, target, bar.timestamp, "take profit")
        return None

    def close_position(self, bar: Bar, reason: str) -> Fill | None:
        if not self.position.is_open:
            return None
        self.pending_order = None
        return self._fill("SELL", self.position.quantity, bar.close, bar.timestamp, reason)

    def shares_for_trade(self, price: float) -> int:
        equity = self.equity(price)
        max_loss_dollars = equity * self.risk.risk_per_trade_pct
        risk_per_share = max(price * self.risk.stop_loss_pct, 0.01)
        risk_sized_shares = math.floor(max_loss_dollars / risk_per_share)

        max_position_value = equity * self.risk.max_position_value_pct
        value_sized_shares = math.floor(max_position_value / price)

        available_cash = max(self.cash - self.risk.min_cash_buffer, 0)
        cash_sized_shares = math.floor(available_cash / price)

        return max(0, min(risk_sized_shares, value_sized_shares, cash_sized_shares))

    def _fill(
        self,
        side: OrderSide,
        quantity: int,
        price: float,
        timestamp: datetime,
        reason: str,
    ) -> Fill:
        commission = quantity * self.risk.commission_per_share

        if side == "BUY":
            total_cost = quantity * price + commission
            if total_cost > self.cash:
                quantity = math.floor(max(self.cash - commission, 0) / price)
                total_cost = quantity * price + commission
            if quantity <= 0:
                raise RuntimeError("insufficient cash for buy order")
            self.cash -= total_cost
            self.position = Position(
                quantity=quantity,
                avg_price=price,
                stop_price=price * (1 - self.risk.stop_loss_pct),
                target_price=price * (1 + self.risk.take_profit_pct),
            )
        else:
            quantity = min(quantity, self.position.quantity)
            proceeds = quantity * price - commission
            self.cash += proceeds
            self.realized_pnl += (price - self.position.avg_price) * quantity - commission
            self.position = Position()

        fill = Fill(
            timestamp=timestamp,
            side=side,
            quantity=quantity,
            price=price,
            reason=reason,
            cash_after=self.cash,
            position_after=self.position.quantity,
        )
        self.fills.append(fill)
        return fill


class BacktestEngine:
    def __init__(self, strategy: MomentumVwapStrategy, broker: PaperBroker) -> None:
        self.strategy = strategy
        self.broker = broker
        self.equity_curve: list[tuple[datetime, float]] = []

    def run(self, bars: list[Bar], verbose: bool = False, replay_delay: float = 0.0) -> Performance:
        if len(bars) < 2:
            raise ValueError("need at least two bars to run")

        bars = sorted(bars, key=lambda bar: bar.timestamp)
        for index, bar in enumerate(bars):
            self.broker.on_new_bar(bar)
            self.broker.fill_pending_at_open(bar)
            self.broker.check_protective_exits(bar)

            is_last_bar = index == len(bars) - 1
            next_bar_is_new_day = not is_last_bar and bars[index + 1].timestamp.date() != bar.timestamp.date()

            halted = self.broker.daily_loss_limit_hit(bar.close)
            signal = self.strategy.on_bar(bar, self.broker.position, halted)

            if next_bar_is_new_day or is_last_bar:
                self.broker.close_position(bar, "session close")
                self.broker.pending_order = None
            elif signal.action == "BUY" and not self.broker.position.is_open:
                quantity = self.broker.shares_for_trade(bar.close)
                order = Order("BUY", quantity, signal.reason, bar.timestamp)
                self.broker.submit_market_order(order)
            elif signal.action == "SELL" and self.broker.position.is_open:
                order = Order("SELL", self.broker.position.quantity, signal.reason, bar.timestamp)
                self.broker.submit_market_order(order)

            equity = self.broker.equity(bar.close)
            self.equity_curve.append((bar.timestamp, equity))

            if verbose:
                print_bar_status(bar, signal, self.broker, equity)
            if replay_delay > 0:
                time.sleep(replay_delay)

        return self.performance()

    def performance(self) -> Performance:
        ending_equity = self.equity_curve[-1][1] if self.equity_curve else self.broker.cash
        pnl = ending_equity - self.broker.risk.starting_cash
        trades = pair_trades(self.broker.fills)
        wins = sum(1 for trade in trades if trade > 0)
        losses = sum(1 for trade in trades if trade <= 0)
        max_drawdown_pct = calculate_max_drawdown(self.equity_curve)
        return Performance(
            starting_cash=self.broker.risk.starting_cash,
            ending_equity=ending_equity,
            pnl=pnl,
            return_pct=(pnl / self.broker.risk.starting_cash) * 100,
            trades=len(trades),
            wins=wins,
            losses=losses,
            win_rate_pct=(wins / len(trades) * 100) if trades else 0.0,
            max_drawdown_pct=max_drawdown_pct,
        )


class AlpacaDataClient:
    """Small dependency-free client for Alpaca historical stock bars."""

    def __init__(
        self,
        api_key_id: str | None = None,
        api_secret_key: str | None = None,
        base_url: str = "https://data.alpaca.markets",
        timeout: float = 30.0,
    ) -> None:
        self.api_key_id = api_key_id or os.getenv("ALPACA_API_KEY_ID")
        self.api_secret_key = api_secret_key or os.getenv("ALPACA_API_SECRET_KEY")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.ssl_context = build_ssl_context()

        if not self.api_key_id or not self.api_secret_key:
            raise ValueError(
                "Alpaca credentials are required. Set ALPACA_API_KEY_ID and "
                "ALPACA_API_SECRET_KEY, or pass --alpaca-api-key-id and "
                "--alpaca-api-secret-key."
            )

    def stock_bars(
        self,
        symbol: str,
        start: datetime,
        end: datetime,
        timeframe: str = "1Min",
        feed: str = "iex",
        adjustment: str = "raw",
        limit: int = 10_000,
    ) -> list[Bar]:
        symbol = symbol.upper()
        bars: list[Bar] = []
        page_token: str | None = None

        while True:
            params = {
                "timeframe": timeframe,
                "start": to_rfc3339(start),
                "end": to_rfc3339(end),
                "limit": str(limit),
                "adjustment": adjustment,
                "feed": feed,
                "sort": "asc",
            }
            if page_token:
                params["page_token"] = page_token

            payload = self._get_json(f"/v2/stocks/{urllib.parse.quote(symbol)}/bars", params)
            raw_bars = payload.get("bars", [])
            if isinstance(raw_bars, dict):
                raw_bars = raw_bars.get(symbol, [])

            bars.extend(alpaca_bar_to_bar(raw_bar) for raw_bar in raw_bars)
            page_token = payload.get("next_page_token")
            if not page_token:
                break

        if not bars:
            raise ValueError(f"Alpaca returned no bars for {symbol} in the requested range")
        return bars

    def _get_json(self, path: str, params: dict[str, str]) -> dict:
        query = urllib.parse.urlencode(params)
        request = urllib.request.Request(
            f"{self.base_url}{path}?{query}",
            headers={
                "Accept": "application/json",
                "APCA-API-KEY-ID": self.api_key_id or "",
                "APCA-API-SECRET-KEY": self.api_secret_key or "",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout, context=self.ssl_context) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Alpaca request failed with HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, ssl.SSLCertVerificationError):
                raise RuntimeError(alpaca_ssl_help(exc.reason)) from exc
            raise RuntimeError(f"Alpaca request failed: {exc.reason}") from exc


def build_ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def alpaca_ssl_help(error: ssl.SSLCertVerificationError) -> str:
    python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    return (
        "Alpaca HTTPS certificate verification failed. On macOS with python.org "
        "Python, run this once, then retry:\n"
        f"  open '/Applications/Python {python_version}/Install Certificates.command'\n"
        "If you use a different Python version, open that version's "
        "'Install Certificates.command' instead. Original SSL error: "
        f"{error}"
    )


def parse_timestamp(value: str) -> datetime:
    value = value.strip()
    formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M",
    ]
    for fmt in formats:
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            pass
    try:
        normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
        return datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"could not parse timestamp: {value}") from exc


def parse_market_datetime(value: str, end_of_day: bool = False) -> datetime:
    value = value.strip()
    if len(value) == 10 and value.count("-") == 2:
        parsed_date = datetime.strptime(value, "%Y-%m-%d").date()
        market_time = clock_time(23, 59, 59) if end_of_day else clock_time(0, 0)
        return datetime.combine(parsed_date, market_time, tzinfo=MARKET_TIMEZONE)

    parsed = parse_timestamp(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=MARKET_TIMEZONE)
    return parsed.astimezone(MARKET_TIMEZONE)


def to_rfc3339(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=MARKET_TIMEZONE)
    value = value.astimezone(timezone.utc).replace(microsecond=0)
    return value.isoformat().replace("+00:00", "Z")


def alpaca_bar_to_bar(raw_bar: dict) -> Bar:
    timestamp = parse_timestamp(str(raw_bar["t"]))
    if timestamp.tzinfo is not None:
        timestamp = timestamp.astimezone(MARKET_TIMEZONE).replace(tzinfo=None)
    return Bar(
        timestamp=timestamp,
        open=float(raw_bar["o"]),
        high=float(raw_bar["h"]),
        low=float(raw_bar["l"]),
        close=float(raw_bar["c"]),
        volume=int(raw_bar["v"]),
    )


def load_csv_bars(path: Path) -> list[Bar]:
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    with path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = required - columns
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        bars = [
            Bar(
                timestamp=parse_timestamp(row["timestamp"]),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=int(float(row["volume"])),
            )
            for row in reader
        ]
    if not bars:
        raise ValueError(f"{path} did not contain any bars")
    return bars


def generate_demo_bars(days: int, symbol_seed: str = "DEMO") -> list[Bar]:
    seed = sum(ord(char) for char in symbol_seed)
    rng = random.Random(seed)
    bars: list[Bar] = []
    start_date = datetime.now().date() - timedelta(days=days + 7)
    price = 100 + rng.random() * 30
    generated_days = 0
    day_offset = 0

    while generated_days < days:
        day = start_date + timedelta(days=day_offset)
        day_offset += 1
        if day.weekday() >= 5:
            continue

        session_start = datetime.combine(day, clock_time(9, 30))
        drift = rng.uniform(-0.00008, 0.00018)
        intraday_wave = rng.uniform(0.0005, 0.0015)

        for minute in range(390):
            timestamp = session_start + timedelta(minutes=minute)
            open_price = price
            wave = math.sin(minute / 32) * intraday_wave
            shock = rng.gauss(drift + wave, 0.0012)
            close = max(1.0, open_price * (1 + shock))
            spread = abs(rng.gauss(0.0015, 0.0005))
            high = max(open_price, close) * (1 + spread)
            low = min(open_price, close) * (1 - spread)
            volume = int(rng.uniform(2_000, 25_000) * (1.5 if minute < 30 or minute > 360 else 1.0))
            bars.append(Bar(timestamp, open_price, high, low, close, volume))
            price = close
        generated_days += 1

    return bars


def write_fills(path: Path, fills: Iterable[Fill]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        fieldnames = [
            "timestamp",
            "side",
            "quantity",
            "price",
            "reason",
            "cash_after",
            "position_after",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for fill in fills:
            row = asdict(fill)
            row["timestamp"] = fill.timestamp.isoformat(sep=" ")
            writer.writerow(row)


def write_equity_curve(path: Path, equity_curve: Iterable[tuple[datetime, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "equity"])
        for timestamp, equity in equity_curve:
            writer.writerow([timestamp.isoformat(sep=" "), f"{equity:.2f}"])


def write_summary(path: Path, performance: Performance, config: argparse.Namespace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    secret_keys = {"alpaca_api_key_id", "alpaca_api_secret_key"}
    payload = {
        "performance": asdict(performance),
        "settings": {
            key: value
            for key, value in vars(config).items()
            if key not in secret_keys and (isinstance(value, (str, int, float, bool)) or value is None)
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def pair_trades(fills: list[Fill]) -> list[float]:
    open_fill: Fill | None = None
    trades: list[float] = []
    for fill in fills:
        if fill.side == "BUY":
            open_fill = fill
        elif fill.side == "SELL" and open_fill is not None:
            quantity = min(fill.quantity, open_fill.quantity)
            trades.append((fill.price - open_fill.price) * quantity)
            open_fill = None
    return trades


def calculate_max_drawdown(equity_curve: list[tuple[datetime, float]]) -> float:
    peak = -math.inf
    max_drawdown = 0.0
    for _, equity in equity_curve:
        peak = max(peak, equity)
        if peak > 0:
            drawdown = (peak - equity) / peak
            max_drawdown = max(max_drawdown, drawdown)
    return max_drawdown * 100


def print_bar_status(bar: Bar, signal: Signal, broker: PaperBroker, equity: float) -> None:
    print(
        f"{bar.timestamp:%Y-%m-%d %H:%M} "
        f"close={bar.close:8.2f} "
        f"signal={signal.action:<4} "
        f"pos={broker.position.quantity:<5} "
        f"cash={broker.cash:10.2f} "
        f"equity={equity:10.2f} "
        f"{signal.reason}"
    )


def print_performance(performance: Performance, fills: list[Fill]) -> None:
    print("\nPerformance")
    print("-----------")
    print(f"Starting cash:   ${performance.starting_cash:,.2f}")
    print(f"Ending equity:   ${performance.ending_equity:,.2f}")
    print(f"P/L:             ${performance.pnl:,.2f} ({performance.return_pct:.2f}%)")
    print(f"Round trips:      {performance.trades}")
    print(f"Win rate:         {performance.win_rate_pct:.1f}%")
    print(f"Max drawdown:     {performance.max_drawdown_pct:.2f}%")
    print(f"Fills:            {len(fills)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Paper day-trading bot with EMA/VWAP/RSI strategy and risk controls."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    for command in ("backtest", "paper"):
        sub = subparsers.add_parser(command)
        data = sub.add_mutually_exclusive_group(required=True)
        data.add_argument("--csv", type=Path, help="Intraday OHLCV CSV with timestamp/open/high/low/close/volume.")
        data.add_argument("--demo", action="store_true", help="Use generated intraday demo bars.")
        data.add_argument("--alpaca", action="store_true", help="Fetch historical bars from Alpaca Market Data API.")
        sub.add_argument("--symbol", default="DEMO", help="Symbol label used for demo-data seeding.")
        sub.add_argument("--days", type=int, default=10, help="Number of demo trading days.")
        sub.add_argument("--start", help="Alpaca start date/time in market time, e.g. 2026-05-01 or 2026-05-01 09:30.")
        sub.add_argument("--end", help="Alpaca end date/time in market time, e.g. 2026-05-10 or 2026-05-10 16:00.")
        sub.add_argument("--timeframe", default="1Min", help="Alpaca bar timeframe, such as 1Min, 5Min, or 1Day.")
        sub.add_argument("--feed", default="iex", help="Alpaca data feed. Use iex for the free feed or sip if subscribed.")
        sub.add_argument("--adjustment", default="raw", help="Alpaca adjustment mode, such as raw, split, dividend, or all.")
        sub.add_argument("--alpaca-api-key-id", help="Alpaca API key ID. Prefer ALPACA_API_KEY_ID instead.")
        sub.add_argument("--alpaca-api-secret-key", help="Alpaca API secret key. Prefer ALPACA_API_SECRET_KEY instead.")
        sub.add_argument("--alpaca-base-url", default="https://data.alpaca.markets")
        sub.add_argument("--starting-cash", type=float, default=25_000.0)
        sub.add_argument("--risk-per-trade-pct", type=float, default=0.005)
        sub.add_argument("--max-position-value-pct", type=float, default=0.25)
        sub.add_argument("--stop-loss-pct", type=float, default=0.004)
        sub.add_argument("--take-profit-pct", type=float, default=0.008)
        sub.add_argument("--max-daily-loss-pct", type=float, default=0.015)
        sub.add_argument("--commission-per-share", type=float, default=0.0)
        sub.add_argument("--fast-ema", type=int, default=9)
        sub.add_argument("--slow-ema", type=int, default=21)
        sub.add_argument("--rsi-period", type=int, default=14)
        sub.add_argument("--min-rsi", type=float, default=50.0)
        sub.add_argument("--max-rsi", type=float, default=72.0)
        sub.add_argument("--out-dir", type=Path, default=Path("runs"))
        sub.add_argument("--verbose", action="store_true")
        sub.add_argument("--replay-delay", type=float, default=0.0, help="Seconds between bars.")

    return parser


def bars_from_args(args: argparse.Namespace) -> list[Bar]:
    if args.csv:
        return load_csv_bars(args.csv)
    if args.alpaca:
        start = parse_market_datetime(args.start)
        end = parse_market_datetime(args.end, end_of_day=True)
        client = AlpacaDataClient(
            api_key_id=args.alpaca_api_key_id,
            api_secret_key=args.alpaca_api_secret_key,
            base_url=args.alpaca_base_url,
        )
        return client.stock_bars(
            symbol=args.symbol,
            start=start,
            end=end,
            timeframe=args.timeframe,
            feed=args.feed,
            adjustment=args.adjustment,
        )
    return generate_demo_bars(args.days, args.symbol)


def run_command(args: argparse.Namespace) -> int:
    if args.fast_ema >= args.slow_ema:
        raise ValueError("--fast-ema must be lower than --slow-ema")
    if args.days <= 0:
        raise ValueError("--days must be positive")
    if args.alpaca and (not args.start or not args.end):
        raise ValueError("--start and --end are required with --alpaca")

    bars = bars_from_args(args)
    risk = RiskConfig(
        starting_cash=args.starting_cash,
        risk_per_trade_pct=args.risk_per_trade_pct,
        max_position_value_pct=args.max_position_value_pct,
        stop_loss_pct=args.stop_loss_pct,
        take_profit_pct=args.take_profit_pct,
        max_daily_loss_pct=args.max_daily_loss_pct,
        commission_per_share=args.commission_per_share,
    )
    strategy_config = StrategyConfig(
        fast_ema=args.fast_ema,
        slow_ema=args.slow_ema,
        rsi_period=args.rsi_period,
        min_rsi=args.min_rsi,
        max_rsi=args.max_rsi,
    )
    broker = PaperBroker(risk)
    engine = BacktestEngine(MomentumVwapStrategy(strategy_config), broker)
    delay = args.replay_delay if args.command == "paper" else 0.0
    performance = engine.run(bars, verbose=args.verbose or args.command == "paper", replay_delay=delay)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = args.out_dir / f"{args.command}-{args.symbol}-{stamp}"
    write_fills(run_dir / "fills.csv", broker.fills)
    write_equity_curve(run_dir / "equity.csv", engine.equity_curve)
    write_summary(run_dir / "summary.json", performance, args)

    print_performance(performance, broker.fills)
    print(f"\nSaved run files to: {run_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run_command(args)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
