"""Download confirmed planets from the NASA Exoplanet Archive into docs/data.json."""
import json
from datetime import date
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

QUERY = ("select pl_name,disc_year,discoverymethod,pl_orbper,pl_bmasse,pl_rade "
         "from pscomppars")
URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?" + urlencode(
    {"query": QUERY, "format": "json"})

with urlopen(URL, timeout=120) as response:
    planets = json.load(response)

out = Path(__file__).parent / "docs" / "data.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps({"fetched": date.today().isoformat(), "planets": planets},
                          separators=(",", ":")), encoding="utf-8")
print(f"Saved {len(planets)} planets to {out}")
