"""Demo data import: data/oderdelta (Oder Delta camera-trap subset + orthophotos) -> inputs/oder_<site>/.

uv run python -m backend.oderdelta            # all sites with animal photos

Per site: photos/ (hard links, named by time so the burst order is kept), aerial.png (the 100 m
orthophoto, hard link) and camera.json with only what ortho.json gives: the camera position (its centre)
and the aerial image's placement. Photos where the camera had been moved (MOVED) are left out.
"""

import json
import math
import os
from pathlib import Path

from backend.detect_species import INPUTS

DATA = Path(os.environ.get("ODERDELTA_DIR", "data/oderdelta"))
COUNTRY = {"DE": "DEU", "PL": "POL"}
# photos whose view does not match the rest of their site (camera moved or being set up), by mediaID prefix
MOVED = ("5d6cdc5f", "dc2f12ce", "974b60ae", "3242c7f4", "3e8d8fe0", "4f2b3c36")
A, F = 6378137.0, 1 / 298.257222101  # GRS80 (ETRS89)
E2 = F * (2 - F)
# orthophoto grids: transverse Mercator (central meridian, scale, false easting, false northing)
TM = {"EPSG:25833": (15, 0.9996, 500_000, 0), "EPSG:2180": (19, 0.9993, 500_000, -5_300_000)}


def tm_inverse(E: float, N: float, crs: str) -> tuple[float, float]:
    """Grid easting / northing -> lat, lon (Snyder's series, mm-level over these 100 m boxes)."""
    lon0, k0, FE, FN = TM[crs]
    ep2 = E2 / (1 - E2)
    mu = (N - FN) / k0 / (A * (1 - E2 / 4 - 3 * E2 ** 2 / 64 - 5 * E2 ** 3 / 256))
    e1 = (1 - math.sqrt(1 - E2)) / (1 + math.sqrt(1 - E2))
    p = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * math.sin(2 * mu) + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * math.sin(4 * mu)
         + 151 * e1 ** 3 / 96 * math.sin(6 * mu))
    s2 = math.sin(p) ** 2
    C, T = ep2 * math.cos(p) ** 2, math.tan(p) ** 2
    Nn, R = A / math.sqrt(1 - E2 * s2), A * (1 - E2) / (1 - E2 * s2) ** 1.5
    D = (E - FE) / (Nn * k0)
    lat = p - Nn * math.tan(p) / R * (D ** 2 / 2 - (5 + 3 * T + 10 * C - 4 * C ** 2 - 9 * ep2) * D ** 4 / 24
                                      + (61 + 90 * T + 298 * C + 45 * T ** 2 - 252 * ep2 - 3 * C ** 2) * D ** 6 / 720)
    lon = (D - (1 + 2 * T + C) * D ** 3 / 6 + (5 - 2 * C + 28 * T - 3 * C ** 2 + 8 * ep2 + 24 * T ** 2) * D ** 5 / 120) / math.cos(p)
    return math.degrees(lat), lon0 + math.degrees(lon)


def ortho_placement(o: dict) -> tuple[list, float]:
    """Leaflet bounds (unrotated square, true metres) + clockwise rotation (°) of the ortho's grid north."""
    b = o["bbox_EN"]
    cE, cN = (b["minE"] + b["maxE"]) / 2, (b["minN"] + b["maxN"]) / 2
    lat, lon = tm_inverse(cE, cN, o["crs"])
    s2 = math.sin(math.radians(lat)) ** 2
    m_lat = math.radians(1) * A * (1 - E2) / (1 - E2 * s2) ** 1.5  # metres per degree, WGS84 ~ GRS80
    m_lon = math.radians(1) * A / math.sqrt(1 - E2 * s2) * math.cos(math.radians(lat))

    def en(E, N):  # -> metres east / north of the centre
        la, lo = tm_inverse(E, N, o["crs"])
        return (lo - lon) * m_lon, (la - lat) * m_lat
    ne, nn = en(cE, b["maxN"])  # middle of the top edge
    rot = math.degrees(math.atan2(ne, nn))
    half_n, half_e = math.hypot(ne, nn), math.hypot(*en(b["maxE"], cN))
    return [[lat - half_n / m_lat, lon - half_e / m_lon], [lat + half_n / m_lat, lon + half_e / m_lon]], round(rot, 3)


def link(src: Path, dst: Path):
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)  # same disk: no copy
    except OSError:
        dst.write_bytes(src.read_bytes())


def import_site(dep: dict) -> str | None:
    site = dep["locationName"]
    animals = [i for i in dep["images"] if i["kind"] == "animal"]
    if not animals:
        return None
    name = "oder_" + site.lower().replace("-", "_").strip("_")
    out = INPUTS / name
    (out / "photos").mkdir(parents=True, exist_ok=True)
    for i in sorted(dep["images"], key=lambda i: i["timestamp"]):
        if Path(i["localPath"]).name.startswith(MOVED):
            continue
        fn = i["timestamp"].replace(":", "-") + "_" + Path(i["localPath"]).name
        link(DATA / i["localPath"], out / "photos" / fn)
    o = json.loads((DATA / site / "ortho.json").read_text())
    link(DATA / site / "ortho.png", out / "aerial.png")
    bounds, rot = ortho_placement(o)
    cam = {"title": f"Oder Delta {site.rstrip('-')}",
           **({"country": COUNTRY[site.split("-")[1]]} if site.split("-")[1] in COUNTRY else {}),  # 68-B-: unknown
           "lat": o["centre"]["lat"], "lon": o["centre"]["lon"],  # the camera: ortho.json's centre
           "aerial": {"image": "aerial.png", "bounds": bounds, "rotate": rot,  # grid north vs true north
                      "credit": o.get("attribution", "")},
           "credit": f"Camera trap observations in Oder Delta 2022-2024 (Sharma et al. 2026, CC BY 4.0), "
                     f"site {site}; orthophoto {o.get('attribution', '')}"}
    (out / "camera.json").write_text(json.dumps(cam, indent=2, ensure_ascii=False) + "\n")
    return name


def main():
    m = json.loads((DATA / "manifest.json").read_text())
    for dep in m["deployments"]:
        if (name := import_site(dep)):
            print(dep["locationName"], "->", INPUTS / name)


if __name__ == "__main__":
    main()
