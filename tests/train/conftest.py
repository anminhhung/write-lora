import sys
from pathlib import Path

# train/ is a script dir (not a package): make `import moe_fast` / `import common` work.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "train"))
