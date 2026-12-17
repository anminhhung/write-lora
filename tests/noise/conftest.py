from pathlib import Path

import pytest

from vrw.glossary import Term

ROOT = Path(__file__).resolve().parents[2]
PROFILES = ROOT / "configs" / "noise_profiles.yaml"


@pytest.fixture
def glossary():
    return {
        "telecom": [Term("gói cước", "telecom", "dịch vụ", ["goi cuoc", "gói cướt", "gói cướcc"], "seed"),
                    Term("thuê bao", "telecom", "dịch vụ", ["thue bao", "thuê bau"], "seed")],
        "y_te": [Term("tăng huyết áp", "y_te", "bệnh lý", ["tang huyet ap", "tăng huyếc áp", "tăn huyết áp"],
                      "seed")],
    }


@pytest.fixture
def news():
    return (ROOT / "tests" / "fixtures" / "news_sentences_500.txt").read_text(encoding="utf-8").split("\n")[:-1]
