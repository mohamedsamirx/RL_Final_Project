"""Recheck the new studies without overwriting their historical evidence."""
from pathlib import Path
import importlib,json,shutil,tempfile
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/review_2026_10_30'


def main():
    checks=[('verify_mechanism_replication','reports/mechanism_replication'),
            ('verify_economic_consistency','reports/economic_consistency'),
            ('verify_economic_consistency_report','reports/economic_consistency'),
            ('verify_control_timing','reports/control_timing'),
            ('verify_control_timing_report','reports/control_timing')]
    records=[]
    for name,folder in checks:
        module=importlib.import_module(name)
        with tempfile.TemporaryDirectory(dir=OUT) as temp:
            shadow=Path(temp)/'report';shutil.copytree(ROOT/folder,shadow);module.OUT=shadow
            try:
                module.main(0) if name=='verify_mechanism_replication' else module.main()
                records.append(dict(verifier=name,passed=True,shadow_outputs_only=True))
            except Exception as error:records.append(dict(verifier=name,passed=False,error=repr(error)))
    (OUT/'prior_checks.json').write_text(json.dumps(records,indent=2)+'\n')
    if not all(r['passed'] for r in records):raise RuntimeError('Existing-study audit failed; see prior_checks.json')


if __name__=='__main__':main()
