import csv
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("collect_volumes", ROOT / "analysis/ds004332_gcp/collect_volumes.py")
cv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv)


def test_qc_label_zero_volume_is_not_missing():
    qspec = importlib.util.spec_from_file_location("qc_sheet", ROOT / "analysis/ds004332_gcp/qc_sheet.py")
    qc = importlib.util.module_from_spec(qspec)
    qspec.loader.exec_module(qc)
    assert qc.hippo_label({"Left-Hippocampus": 0.0, "Right-Hippocampus": 0.0}) == "L 0 / R 0 mm3"
    assert qc.hippo_label({}) == "no stats"


def test_bids_fields_conditions():
    f = cv.bids_fields("sub-05_acq-mpragepmcoff_rec-wore_run-03")
    assert f == {"sub": "05", "acq": "mpragepmcoff", "rec": "wore", "run": "03", "condition": "shake", "pmc": "off"}
    assert cv.bids_fields("sub-01_acq-mpragepmcon_rec-wre_run-01")["pmc"] == "on"
    assert cv.bids_fields("sub-01_acq-mpragepmcon_rec-wre_run-01")["condition"] == "still"


def test_failed_scan_is_empty_not_zero(tmp_path, monkeypatch):
    out = tmp_path / "out"
    ok = out / "sub-01_acq-mpragepmcoff_rec-wore_run-02" / "stats"
    ok.mkdir(parents=True)
    (ok / "aseg+DKT.VINN.stats").write_text(
        "# header\n 13  17  4539  4527.3  Left-Hippocampus  80 7 47 108 61\n"
        " 28  53  4544  4561.7  Right-Hippocampus  80 7 51 110 59\n")
    status = tmp_path / "status.tsv"
    status.write_text("sub-01_acq-mpragepmcoff_rec-wore_run-02\tDONE\t200\tt\n"
                      "sub-02_acq-mpragepmcoff_rec-wore_run-02\tFAILED\trc=99\tt\n")
    out_csv = tmp_path / "v.csv"
    monkeypatch.setattr("sys.argv", ["x", str(out), str(status), str(out_csv)])
    assert cv.main() == 0
    rows = {r["sid"]: r for r in csv.DictReader(open(out_csv))}
    assert float(rows["sub-01_acq-mpragepmcoff_rec-wore_run-02"]["Total-Hippocampus"]) == 4527.3 + 4561.7
    assert rows["sub-02_acq-mpragepmcoff_rec-wore_run-02"]["Left-Hippocampus"] == ""
    assert rows["sub-02_acq-mpragepmcoff_rec-wore_run-02"]["Total-Hippocampus"] == ""
