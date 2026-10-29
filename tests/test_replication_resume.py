"""A failed availability probe must preserve the original acquisition evidence."""
from pathlib import Path
import json
import sys
from types import SimpleNamespace
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


@pytest.mark.parametrize('fit_exists',[False,True])
def test_unavailable_or_evaluated_attempt_is_never_moved(tmp_path,monkeypatch,fit_exists):
    import resume_mechanism_replication as resume
    config=tmp_path/'configs/panel.json';config.parent.mkdir()
    config.write_text(json.dumps({'blocks':[{'name':'calendar_01','warmup_start':'2026-10-01'}]}))
    out=tmp_path/'reports/panel';folder=out/'calendar_01';folder.mkdir(parents=True)
    failure=folder/'data_failure.json';failure.write_text('{"error":"original"}\n')
    if fit_exists:(folder/'forecast.npz').write_bytes(b'preserve')
    monkeypatch.setattr(resume,'CONFIG',config);monkeypatch.setattr(resume,'OUT',out)
    monkeypatch.setattr(resume,'verify_lock',lambda:None)
    monkeypatch.setattr(resume.requests,'head',lambda *a,**k:SimpleNamespace(status_code=404))
    with pytest.raises(RuntimeError):resume.main(0,'2026-10-28')
    assert failure.read_text()=='{"error":"original"}\n'
    assert not (out/'attempts').exists()
