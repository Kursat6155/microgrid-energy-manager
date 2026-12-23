"""Time-of-use tariff bands in local Europe/Rome time.

Band definitions (local clock hour at the START of the hour):
  F1: Monday-Friday, 08:00-19:00 (hours 8..18)
  F2: Monday-Friday, 07:00-08:00 and 19:00-23:00, Saturday 07:00-23:00
  F3: all other times, including all of Sunday

Public holidays are ignored and treated like ordinary weekdays. Daylight
saving transitions follow the Europe/Rome timezone database.
"""

from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from .config import TIMEZONE_NAME, MicrogridConfig

ROME = ZoneInfo(TIMEZONE_NAME)


def to_local(ts_utc: datetime) -> datetime:
    """Convert an aware or naive UTC timestamp to local Europe/Rome time."""
    if ts_utc.tzinfo is None:
        ts_utc = ts_utc.replace(tzinfo=timezone.utc)
    return ts_utc.astimezone(ROME)


def tariff_band(ts_utc: datetime) -> str:
    """Return ``F1``, ``F2`` or ``F3`` for the local hour starting at ``ts_utc``."""
    local = to_local(ts_utc)
    weekday = local.weekday()  # Monday=0, Sunday=6
    hour = local.hour
    if weekday <= 4:  # Monday-Friday
        if 8 <= hour < 19:
            return "F1"
        if 7 <= hour < 8 or 19 <= hour < 23:
            return "F2"
        return "F3"
    if weekday == 5:  # Saturday
        if 7 <= hour < 23:
            return "F2"
        return "F3"
    return "F3"  # Sunday


def tariff_price(ts_utc: datetime, config: MicrogridConfig) -> float:
    """Return the import price in EUR/kWh for the hour starting at ``ts_utc``."""
    band = tariff_band(ts_utc)
    if band == "F1":
        return config.tariff_f1_eur_per_kwh
    if band == "F2":
        return config.tariff_f2_eur_per_kwh
    return config.tariff_f3_eur_per_kwh


def tariff_series(timestamps, config: MicrogridConfig):
    """Vectorised helper returning ``(bands, prices)`` for an iterable of UTC datetimes."""
    bands = [tariff_band(ts) for ts in timestamps]
    lookup = {
        "F1": config.tariff_f1_eur_per_kwh,
        "F2": config.tariff_f2_eur_per_kwh,
        "F3": config.tariff_f3_eur_per_kwh,
    }
    return bands, [lookup[b] for b in bands]
