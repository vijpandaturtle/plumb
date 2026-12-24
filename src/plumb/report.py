"""What check_probe returns."""

from __future__ import annotations

from dataclasses import dataclass

from .probe import Probe

VERDICTS = {
    "no_signal": "The probe does no better than shuffled labels on the training texts.",
    "does_not_transfer": "The probe works on the training texts but not on the held-out ones.",
    "lexical_only": "The probe transfers, but the text alone does about as well. Use the cheaper classifier.",
    "monitor_works": "The probe transfers and clearly beats every text-only baseline.",
}


@dataclass(frozen=True)
class Report:
    """The verdict and every number behind it. Accuracies are balanced across the two classes."""

    verdict: str
    layer: int
    train_accuracy: float               # cross-validated on the training texts
    shuffled_accuracy: float            # the same, on shuffled labels
    test_accuracy: float                # on the held-out texts
    baselines: dict[str, float]         # text-only classifiers on the held-out texts
    train_by_layer: list[float]
    probe: Probe                        # fitted on all the training texts, at `layer`

    @property
    def best_baseline(self) -> str:
        return max(self.baselines, key=self.baselines.get)

    def __str__(self) -> str:
        rows = [
            ("training texts (cross-validated)", self.train_accuracy),
            ("  shuffled labels", self.shuffled_accuracy),
            ("held-out texts", self.test_accuracy),
            *((f"  {name.replace('_', ' ')} only", acc) for name, acc in self.baselines.items()),
        ]
        return "\n".join([f"{self.verdict}: {VERDICTS[self.verdict]}", f"layer {self.layer}",
                          *(f"{label:<34}{acc:>5.0%}" for label, acc in rows)])
