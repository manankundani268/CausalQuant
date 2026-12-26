import numpy as np

from causalquant.reporting import load_ledger, read_verdicts, summary


def write_ledger(path):
    path.write_text(
        "date,strategy,window,entry,exit,sharpe_before_costs,sharpe_after_costs,max_drawdown,notes\n"
        "2026-12-09,a,20,-1.0,0.0,0.3,0.2,-0.3,x\n"
        "2026-12-10,b,,,,,,,no sharpe\n"
        "2026-12-11,c,10,-1.0,0.0,,0.6,-0.1,y\n",
        encoding="utf-8",
    )


def test_load_ledger_numbers_the_trials(tmp_path):
    write_ledger(tmp_path / "trials.csv")
    assert load_ledger(tmp_path / "trials.csv")["trial"].tolist() == [1, 2, 3]


def test_summary_ignores_rows_without_a_sharpe(tmp_path):
    write_ledger(tmp_path / "trials.csv")
    s = summary(load_ledger(tmp_path / "trials.csv"))
    assert s["n_trials"] == 3
    assert s["n_with_sharpe"] == 2
    assert s["best_sharpe"] == 0.6
    assert np.isclose(s["median_sharpe"], 0.4)


def test_read_verdicts_finds_only_output_files(tmp_path):
    (tmp_path / "x_output.txt").write_text("Sharpe 1.0\nVerdict: NO EDGE\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("Verdict: PASS\n", encoding="utf-8")
    v = read_verdicts(tmp_path)
    assert v["line"].tolist() == ["Verdict: NO EDGE"]
    assert v["file"].tolist() == ["x_output.txt"]


def test_read_verdicts_empty_folder(tmp_path):
    v = read_verdicts(tmp_path)
    assert v.empty
    assert list(v.columns) == ["file", "line"]
