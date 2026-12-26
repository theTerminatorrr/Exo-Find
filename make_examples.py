"""Save a few test stars (0, 1: planets; 5, 6: not planets) for the website."""
from pathlib import Path

import pandas as pd

root = Path(__file__).parent
df = pd.read_csv(root / "data" / "raw" / "exoTest.csv")
df.iloc[[0, 1, 5, 6]].to_csv(root / "docs" / "examples.csv", index=False)
print("Saved docs/examples.csv")
