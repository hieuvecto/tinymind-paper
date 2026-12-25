"""Check exact public replay output against the archived 14 numerical lines."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

lines = Path(sys.argv[1]).read_bytes().splitlines(True)
assert len(lines) == 15
assert lines[-1].startswith(b"018f UNAVAILABLE") and b"historical INCONCLUSIVE" in lines[-1]
assert Counter(line.split()[1] for line in lines[:-1]) == {b"PASS": 3, b"FAIL": 7, b"INCONCLUSIVE": 4}
assert sha256(b"".join(lines[:-1])).hexdigest() == "d3520cd6fd074201d28ca8a7cf0fb2f1571ddfbbddff70c8373426392460711c"
print("14/15 confirmed, EXP018F historical only")
