"""Tests for PSI. Data built in memory, no CSVs needed."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mp299.drift import psi, psi_table  # noqa: E402

rng = np.random.default_rng(0)
REF = pd.Series(rng.normal(26, 10, 1000))


def test_same_distribution_has_tiny_psi():
    assert psi(REF, pd.Series(rng.normal(26, 10, 1000))) < 0.1


def test_shifted_distribution_has_big_psi():
    assert psi(REF, pd.Series(rng.normal(43, 10, 1000))) > 0.25


def test_psi_table_picks_the_moved_column():
    ref = pd.DataFrame({"a": REF, "b": REF})
    cur = pd.DataFrame({"a": REF.sample(frac=1, random_state=1).values, "b": REF + 20})
    table = psi_table(ref, cur, ["a", "b"])
    assert max(table, key=table.get) == "b"
