"""Plumb: check whether your probe is true.

    import plumb
    report = plumb.check_probe(train_acts, train_labels, test_acts, test_labels,
                               train_texts=train_texts, test_texts=test_texts)
    report.verdict
"""

from .check import check_probe
from .probe import Probe, fit
from .report import VERDICTS, Report

__all__ = ["VERDICTS", "Probe", "Report", "check_probe", "fit"]
__version__ = "0.0.1"
