"""Windows portability: every text file read/write must name its encoding.

Windows defaults to cp1252, which garbles UTF-8 characters such as "–", "é" or
zero-width spaces used in the datasets and knowledge base.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CALL = re.compile(r"\.(read_text|write_text)\(|\bopen\(")


def test_all_text_io_specifies_encoding():
    offenders = []
    for py in list(ROOT.glob("*.py")) + [p for d in ("advisor", "views", "scripts", "tests")
                                          for p in (ROOT / d).rglob("*.py")]:
        for n, line in enumerate(py.read_text(encoding="utf-8").splitlines(), 1):
            if CALL.search(line) and "CALL" not in line:
                binary = any(mode in line for mode in ("'rb'", '"rb"', "'wb'", '"wb"'))
                if "encoding=" not in line and not binary:
                    offenders.append(f"{py.relative_to(ROOT)}:{n}: {line.strip()}")
    assert not offenders, "Text I/O without encoding= (breaks on Windows):\n" + "\n".join(offenders)
