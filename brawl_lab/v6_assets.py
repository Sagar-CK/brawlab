"""Build the private, versioned factual lookup bundle for v6 from local game data."""
import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from .state_v5 import norm
from .state_v6 import BUILD


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def create(heroes, geometry, levels):
    legends = {}
    for hero in ET.parse(heroes).getroot():
        name = hero.findtext("HeroDisplayName")
        weapons = [hero.findtext("BaseWeapon1"), hero.findtext("BaseWeapon2")]
        if name and all(w and w != "--" for w in weapons):
            legends[norm(name)] = weapons
    geo = json.loads(Path(geometry).read_text())
    names = {e.get("LevelName"): e.findtext("DisplayName") for e in ET.parse(levels).getroot()}
    stages = {norm(names[n]): {"camera": [g["camera_bounds"][k] for k in ("X", "Y", "W", "H")],
                       "collisions": g["collisions"]} for n, g in geo.items()}
    data = {"format": 1, "build": BUILD, "legends": legends,
            "weapons": ["unknown", "unarmed", "gadget"] + sorted({w for ws in legends.values() for w in ws}),
            "stages": stages,
            "source_sha256": {"heroes": hashlib.sha256(Path(heroes).read_bytes()).hexdigest(),
                              "levels": hashlib.sha256(Path(levels).read_bytes()).hexdigest(),
                              "geometry": hashlib.sha256(Path(geometry).read_bytes()).hexdigest()}}
    data["sha256"] = digest(data)
    return data


def load(path):
    data = json.loads(Path(path).read_text())
    if data["sha256"] != digest({k: v for k, v in data.items() if k != "sha256"}):
        raise ValueError("asset bundle checksum mismatch")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--heroes", type=Path, required=True)
    p.add_argument("--levels", type=Path, required=True)
    p.add_argument("--geometry", type=Path, default=Path("data/state/stage_geometry.json"))
    p.add_argument("--out", type=Path, default=Path("data/state/v6-assets.json"))
    a = p.parse_args()
    data = create(a.heroes, a.geometry, a.levels)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(data, indent=2))
    print(json.dumps({"out": str(a.out), "legends": len(data["legends"]), "stages": len(data["stages"]), "sha256": data["sha256"]}))


if __name__ == "__main__":
    main()
