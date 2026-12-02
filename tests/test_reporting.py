"""Reported FruitNet prose must not borrow thesis table numbers."""

from pathlib import Path

from fruitcv.experiment import render_markdown


def _document() -> dict:
    def block(accuracy: float) -> dict:
        test = {
            "accuracy": accuracy,
            "sensitivity": accuracy,
            "specificity": accuracy,
            "f1": accuracy,
            "macro_f1": accuracy,
            "auc": 0.5,
            "support": 10,
        }
        cv = {
            "accuracy": {"mean": accuracy, "std": 0.01},
            "sensitivity": {"mean": accuracy, "std": 0.01},
            "specificity": {"mean": accuracy, "std": 0.01},
            "f1": {"mean": accuracy, "std": 0.01},
        }
        return {"test": test, "cv": cv}

    names = ("SVM", "KNN", "RF", "DT", "ANN")
    pooled = {
        feature: {name: block(0.6) for name in names}
        for feature in ("appendix_scalar", "db1", "sym4", "colour", "combined")
    }
    per_fruit = {
        fruit: {name: block(0.55) for name in names}
        for fruit in ("apple", "guava", "lime", "orange", "pomegranate")
    }
    return {
        "protocol": {
            "split": "stratified hold-out, test",
            "n_train": 80,
            "n_test": 20,
            "cross_validation": "5-fold stratified CV on the training split only",
        },
        "dataset": {
            "counts": {
                "apple": {"good": 10, "bad": 10},
                "guava": {"good": 10, "bad": 10},
                "lime": {"good": 10, "bad": 10},
                "orange": {"good": 10, "bad": 10},
                "pomegranate": {"good": 10, "bad": 10},
                "total": {"good": 50, "bad": 50, "images": 100},
            }
        },
        "pooled": pooled,
        "per_fruit_combined": per_fruit,
        "demo_model": {"classifier": "SVM", "feature_set": "combined", "test": pooled["combined"]["SVM"]["test"]},
    }


def test_fruitnet_report_does_not_quote_the_thesis_tables():
    text = render_markdown(_document())
    assert "Reimplementation on FruitNet" in text
    assert "not" in text.lower()
    assert "Table 4.17" not in text
    assert "Table 4.18" not in text
    assert "96.8" not in text
    assert "97.5" not in text
    assert "95.6" not in text


def test_thesis_quotation_file_keeps_its_citations():
    root = Path(__file__).resolve().parents[1]
    text = (root / "docs" / "original_thesis_results.md").read_text(encoding="utf-8")
    assert "as reported" in text.lower()
    assert "Table 4.17" in text
    assert "Table 4.18" in text
    assert "96.8" in text
    assert "97.5" in text
    assert "95.6" in text
    assert "10.9734/cjast/2021/v40i3631576" in text
    assert "FruitNet" not in text or "not measured on FruitNet" in text
