"""Sonda do catálogo público Sentinel-2 L2A (Earth Search, AWS; sem login): busca cenas de uma área de RO em ago/2024."""
import json
import urllib.request

corpo = json.dumps({"collections": ["sentinel-2-l2a"], "bbox": [-63.5, -10.0, -63.0, -9.5],
                    "datetime": "2024-08-01T00:00:00Z/2024-08-15T23:59:59Z", "limit": 5}).encode()
req = urllib.request.Request("https://earth-search.aws.element84.com/v1/search", data=corpo,
                             headers={"Content-Type": "application/json", "User-Agent": "fogo-ro-preditor/1.0"})
j = json.load(urllib.request.urlopen(req, timeout=60))
fs = j.get("features", [])
print("cenas:", len(fs), "| chaves:", list(j)[:6])
for f in fs[:3]:
    print(f["id"], "nuvem", f["properties"].get("eo:cloud_cover"), "| nir:", f["assets"].get("nir", {}).get("href", "-")[:90])
