from __future__ import annotations

from datetime import datetime, timezone

import pytest

from mgems.config import MicrogridConfig
from mgems.tariff import tariff_band, tariff_price

CFG = MicrogridConfig()


def utc(*args) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


def test_weekday_bands_and_prices() -> None:
    # Monday 2018-03-26 (after DST starts in Europe/Rome, UTC+2)
    assert tariff_band(utc(2018, 3, 26, 5, 0)) == "F2"  # 07:00 local Mon
    assert tariff_price(utc(2018, 3, 26, 5, 0), CFG) == pytest.approx(0.22)
    assert tariff_band(utc(2018, 3, 26, 6, 0)) == "F1"  # 08:00 local Mon
    assert tariff_price(utc(2018, 3, 26, 6, 0), CFG) == pytest.approx(0.28)
    assert tariff_band(utc(2018, 3, 26, 16, 0)) == "F1"  # 18:00 local Mon
    assert tariff_band(utc(2018, 3, 26, 17, 0)) == "F2"  # 19:00 local Mon
    assert tariff_band(utc(2018, 3, 26, 20, 0)) == "F2"  # 22:00 local Mon
    assert tariff_band(utc(2018, 3, 26, 21, 0)) == "F3"  # 23:00 local Mon


def test_weekend_and_sunday() -> None:
    # Saturday 2018-03-24 (still CET, UTC+1)
    assert tariff_band(utc(2018, 3, 24, 5, 0)) == "F3"  # 06:00 local Sat
    assert tariff_band(utc(2018, 3, 24, 6, 0)) == "F2"  # 07:00 local Sat
    assert tariff_band(utc(2018, 3, 24, 21, 0)) == "F2"  # 22:00 local Sat
    assert tariff_band(utc(2018, 3, 24, 22, 0)) == "F3"  # 23:00 local Sat
    # Sunday 2018-03-25 is the DST spring-forward day in Europe/Rome
    for hour in (0, 5, 6, 10, 16, 17, 20, 21, 22, 23):
        assert tariff_band(utc(2018, 3, 25, hour, 0)) == "F3"
        assert tariff_price(utc(2018, 3, 25, hour, 0), CFG) == pytest.approx(0.15)


def test_dst_shift_changes_local_hour() -> None:
    # 2018-10-29 Monday after fall-back (CET, UTC+1): 07:30 UTC is 08:30 local
    assert tariff_band(utc(2018, 10, 29, 7, 0)) == "F1"
    assert tariff_band(utc(2018, 10, 29, 6, 0)) == "F2"  # 07:00 local
    # Same clock UTC on 2018-10-26 Friday before fall-back (CEST, UTC+2):
    # 06:00 UTC is 08:00 local F1, 05:00 UTC is 07:00 local F2.
    assert tariff_band(utc(2018, 10, 26, 6, 0)) == "F1"
    assert tariff_band(utc(2018, 10, 26, 5, 0)) == "F2"
