# V3 clean computational reproduction

A separate source snapshot of commit `15ae127` and an isolated venv reran all
training, validation selection and 24 controller/block/case evaluations. No saved
weights, selection files, training logs or controller outcomes were copied.
Historical processed observations were copied, and cached raw archives were used
for checksum auditing. This is computational reproduction with the same data,
not independent data acquisition or an independent scientific replication.

Status: **passed**. The frozen snapshot's 55 tests passed. All selected settings
match. Checkpoint comparisons pass atol 1e-8/rtol 1e-9. All 72,576
physical/cash/inventory trajectory rows pass atol 2e-5/rtol 1e-9, with maximum
absolute field difference **0**. Timing
and relative MIP-gap fields are not required to match; the original independent
physics/accounting audit and solver-flag diagnosis reran successfully.

See [verification](verification.json), [all trajectory comparisons](trajectory_comparison.json),
[installed packages](installed_packages.txt), [unit-test log](command_0.log),
[full run log](command_1.log), [solver diagnostic log](command_2.log), and
[audit log](command_3.log). Logs record actual execution rather than a resumed
cache replay. Direct dependency pins are in
[repro_requirements.txt](../../configs/repro_requirements.txt).

```bash
uv venv --python python /tmp/solar-v3-repro/venv
uv pip install --python /tmp/solar-v3-repro/venv/bin/python -r configs/repro_requirements.txt
python scripts/reproduce_fcas_clean.py --directory /tmp/solar-v3-repro/replay --python /tmp/solar-v3-repro/venv/bin/python
```

Use a new empty replay directory; the harness deliberately refuses to overwrite
an earlier reproduction. The large replay checkout remains temporary; the
verification, logs and comparison artifacts are retained in the repository.
