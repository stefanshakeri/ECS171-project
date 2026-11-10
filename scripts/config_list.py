"""Print one list from configs/experiment.yaml, space-separated, for the shell scripts.
    python scripts/config_list.py methods|datasets|seeds"""
import sys
from pathlib import Path

import yaml

cfg = yaml.safe_load(open(Path(__file__).resolve().parent.parent / "configs" / "experiment.yaml"))
print(" ".join(str(x) for x in cfg[sys.argv[1]]))
