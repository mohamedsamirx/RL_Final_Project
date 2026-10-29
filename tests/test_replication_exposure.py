from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from replication_exposure import covered_days,raw_days


def test_activity_day_boundary():
    result=covered_days('2026-10-01 00:05:00+10:00','2026-10-22 00:00:00+10:00')
    assert str(result[-1].date())=='2026-10-21'
    assert len(result)==21


def test_archive_granularity():
    assert len(raw_days('PUBLIC_ARCHIVE_DISPATCHPRICE_202602.zip'))==28
    assert len(raw_days('PUBLIC_DISPATCHIS_20261022.zip'))==1
    assert raw_days('unknown.zip')==[]
