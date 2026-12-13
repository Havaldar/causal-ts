"""A small library of label schemas: real categorical series with names and typical effects.

Each schema is a domain (what the series is), its labels in order, whether that order means
something, and for each label a typical effect on a numeric series it drives:

  - level: where it moves that series, in noise sds (the sign is the direction, the size the size);
  - noise: how noisy that series is in the state, as a multiple of its usual noise;
  - dwell: how long the state tends to last, relative to the series' typical dwell.

These are by hand, to make label-effect pairs that make sense (a fault is a short, sharp drop;
a hike raises rates). For ordered schemas the levels follow the order, so a model can learn that
"AA" sits between "AAA" and "A". ``periods`` are the cycles the labels usually follow (in steps
of the domain's usual sampling), or empty for the shared pool.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Schema:
    domain: str
    ordered: bool
    labels: tuple[str, ...]
    level: tuple[float, ...]
    noise: tuple[float, ...]
    dwell: tuple[float, ...]
    periods: tuple[float, ...] = ()  # usual cycles of the labels; () for the generator's pool
    seasonal: bool = False           # the labels nearly always follow a cycle

    def __post_init__(self):
        k = len(self.labels)
        if not (k >= 2 and len(self.level) == len(self.noise) == len(self.dwell) == k):
            raise ValueError(f"{self.domain}: need two labels or more, with one effect each")


SCHEMAS = (
    # Ordered: effects follow the order.
    Schema("credit_rating", True, ("AAA", "AA", "A", "BBB", "BB", "B", "CCC", "D"),
           level=(-2.0, -1.6, -1.1, -0.5, 0.3, 1.2, 2.5, 4.5),   # a spread: higher as the rating falls
           noise=(0.6, 0.7, 0.8, 1.0, 1.3, 1.6, 2.2, 3.0),
           dwell=(3.0, 2.0, 2.0, 2.0, 1.5, 1.0, 0.6, 2.0)),
    Schema("policy_rate_decision", True, ("cut", "hold", "hike"),
           level=(-1.5, 0.0, 1.5), noise=(1.3, 1.0, 1.3), dwell=(0.6, 2.0, 0.6)),
    Schema("business_cycle", True, ("recession", "slowdown", "expansion", "boom"),
           level=(-3.0, -1.0, 0.8, 2.0), noise=(1.8, 1.2, 1.0, 1.2), dwell=(0.6, 0.7, 2.0, 0.6)),
    Schema("volatility_regime", True, ("calm", "normal", "turbulent", "crisis"),
           level=(0.3, 0.0, -0.8, -2.5), noise=(0.5, 1.0, 1.8, 3.0), dwell=(2.0, 2.0, 0.8, 0.4)),
    Schema("weather", True, ("clear", "cloudy", "rain", "storm"),
           level=(1.0, 0.0, -1.2, -3.0), noise=(0.8, 1.0, 1.3, 2.0), dwell=(1.5, 1.0, 0.8, 0.3)),
    Schema("activity", True, ("lying", "sitting", "standing", "walking", "running"),
           level=(-2.0, -1.2, -0.6, 1.0, 3.5), noise=(0.5, 0.6, 0.8, 1.2, 1.8), dwell=(2.0, 2.0, 0.8, 0.8, 0.4),
           periods=(1440.0,)),
    Schema("alert_level", True, ("green", "yellow", "orange", "red"),
           level=(0.0, 0.8, 2.0, 4.0), noise=(1.0, 1.2, 1.5, 2.0), dwell=(3.0, 1.0, 0.5, 0.3)),
    Schema("sentiment", True, ("very_negative", "negative", "neutral", "positive", "very_positive"),
           level=(-2.5, -1.0, 0.0, 1.0, 2.5), noise=(1.5, 1.1, 1.0, 1.1, 1.5), dwell=(0.5, 1.0, 2.0, 1.0, 0.5)),
    # Unordered.
    Schema("machine_status", False, ("running", "idle", "fault", "maintenance"),
           level=(0.0, -2.0, -4.0, -3.0), noise=(1.0, 0.5, 2.0, 0.3), dwell=(3.0, 1.0, 0.2, 0.5)),
    Schema("sleep_stage", False, ("wake", "rem", "light", "deep"),
           level=(2.0, 1.0, 0.0, -1.5), noise=(1.5, 1.3, 0.8, 0.5), dwell=(1.0, 0.8, 1.5, 1.0),
           periods=(2880.0, 180.0), seasonal=True),  # 30-second epochs: a day, and the ~90-minute cycle
    Schema("market_session", False, ("pre_market", "open", "midday", "close", "after_hours"),
           level=(-1.5, 2.5, 0.0, 2.0, -1.8), noise=(0.8, 2.0, 1.0, 1.8, 0.6), dwell=(1.0, 0.6, 1.5, 0.6, 1.0),
           periods=(390.0, 78.0, 96.0), seasonal=True),
    Schema("promotion", False, ("off", "on"),
           level=(0.0, 2.5), noise=(1.0, 1.4), dwell=(4.0, 0.5)),
    Schema("day_type", False, ("weekday", "weekend", "holiday"),
           level=(0.0, -1.5, -2.5), noise=(1.0, 0.8, 1.2), dwell=(3.0, 1.0, 0.3),
           periods=(7.0, 168.0), seasonal=True),
    Schema("store_type", False, ("supermarket", "convenience", "warehouse", "online"),
           level=(0.5, -1.0, 1.5, 0.8), noise=(1.0, 1.3, 0.8, 1.5), dwell=(5.0, 5.0, 5.0, 5.0)),
    Schema("order_side", False, ("buy", "sell", "cancel"),
           level=(1.0, -1.0, 0.0), noise=(1.0, 1.0, 0.6), dwell=(0.5, 0.5, 0.3)),
    Schema("network_status", False, ("connected", "degraded", "offline"),
           level=(0.0, -1.5, -4.0), noise=(1.0, 2.0, 0.3), dwell=(4.0, 0.5, 0.3)),
)

BY_DOMAIN = {s.domain: s for s in SCHEMAS}
