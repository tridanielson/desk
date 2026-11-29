"""Which booster packs each card comes in, and how often - the "Found in" line on the Price Desk.

Source: the open pack-contents data at github.com/taw/magic-sealed-data (the print sheets and pull weights of every
booster product; the same data MTGJSON's booster section is built from). Writes boosters/<set>.json, one small file per
set, plus boosters/index.json - static files the desk reads straight from this site.

  python tools/booster_odds.py [path/to/sealed_basic_data.json]     (downloads it when no path is given)

A card's number is "expected copies per pack": 0.0083 = about 1 pack in 121.
"""
import json
import re
import sys
import urllib.request
from collections import defaultdict
from datetime import date
from pathlib import Path

SRC = "https://raw.githubusercontent.com/taw/magic-sealed-data/master/sealed_basic_data.json"
OUT = Path(__file__).resolve().parents[1] / "boosters"
# what you'd actually buy and open, in the order shown
MAIN = [("", "Booster"), ("draft", "Draft"), ("play", "Play"), ("set", "Set"), ("collector", "Collector"), ("starter", "Starter Deck"),
        ("tournament", "Tournament Deck"), ("jumpstart", "Jumpstart"), ("theme", "Theme"), ("value", "Value"), ("beginner", "Beginner Box")]
# only mentioned for a card that is in none of the above
SIDE = [("box-topper", "Box Topper"), ("prerelease", "Prerelease Pack"), ("promo", "Promo Pack"), ("fat-pack", "Fat Pack"), ("bundle", "Bundle"),
        ("collector-special", "Special Collector"), ("nightmare", "Bundle"), ("showdown", "Standard Showdown")]
SKIP = ("arena", "mtgo", "sample", "six", "jp", "duelspromo", "bonus", "blueprint")


def label_of(b: dict):
    """-> (tier, label) for a booster product, or None for ones not worth showing (online-only, samples...)."""
    code, sc = b["code"], b["set_code"]
    suf = code[len(sc):].lstrip("-") if code.startswith(sc) else code
    if any(s in suf for s in SKIP) or "en" not in (b.get("languages") or ["en"]):
        return None
    if suf == "collector-special":
        return (2, "Special Collector")
    base = re.sub(r"(-[wubrg]|-v?\d+|\d+)$", "", suf)
    for k, name in MAIN:
        if base == k:
            return (1, name)
    for k, name in SIDE:
        if k in suf:
            return (2, name)
    return None


def chances(b: dict) -> dict:
    """card ('set:number' or 'set:number:foil') -> expected copies per pack of this product."""
    out: dict = defaultdict(float)
    total = sum(v["weight"] for v in b["boosters"]) or 1
    for v in b["boosters"]:
        for sheet, count in v["sheets"].items():
            s = b["sheets"][sheet]
            tw = s["total_weight"] or 1
            for card, w in s["cards"].items():
                out[card] += v["weight"] / total * count * w / tw
    return out


def build(data: list) -> dict:
    """-> {card's set: {'b': [labels], 't': [tiers], 'c': {number or number|f: [[label index, chance], ...]}}}"""
    sets: dict = {}
    order = {name: i for i, (_, name) in enumerate(MAIN + SIDE)}
    for b in data:
        lab = label_of(b)
        if not lab:
            continue
        for card, p in chances(b).items():
            parts = card.split(":")
            if len(parts) < 2 or p <= 0:
                continue
            key = parts[1] + ("|f" if parts[2:3] == ["foil"] else "")
            # a card on another set's sheet (a guest card in MH3 packs) is filed under ITS set, with that pack's set named
            where = lab[1] if parts[0] == b["set_code"] else f"{b['set_code'].upper()} {lab[1]}"
            cur = sets.setdefault(parts[0], {}).setdefault(key, {})
            cur[(lab[0], where)] = max(cur.get((lab[0], where), 0), p)
    out = {}
    for sc, cards in sets.items():
        labels = sorted({k for c in cards.values() for k in c}, key=lambda k: (k[0], order.get(k[1].split(" ", 1)[-1] if k[1] not in order else k[1], 99), k[1]))
        idx = {k: i for i, k in enumerate(labels)}
        out[sc] = {"v": 1, "b": [k[1] for k in labels], "t": [k[0] for k in labels],
                   "c": {num: sorted([[idx[k], float(f"{p:.4g}")] for k, p in c.items()]) for num, c in sorted(cards.items())}}
    return out


def main() -> int:
    if len(sys.argv) > 1:
        data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    else:
        with urllib.request.urlopen(SRC, timeout=120) as r:
            data = json.loads(r.read().decode("utf-8"))
    if not isinstance(data, list) or len(data) < 500:
        print("That doesn't look like the pack data (too small) - nothing changed.")
        return 1
    sets = build(data)
    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("*.json"):
        if old.stem not in sets and old.stem != "index":
            old.unlink()
    for sc, body in sets.items():
        (OUT / f"{sc}.json").write_text(json.dumps(body, separators=(",", ":")), encoding="utf-8")
    known = sorted(sets)
    idx = OUT / "index.json"
    was = json.loads(idx.read_text(encoding="utf-8")) if idx.exists() else {}
    if was.get("sets") != known or not was.get("at"):
        idx.write_text(json.dumps({"at": date.today().isoformat(), "sets": known}, separators=(",", ":")), encoding="utf-8")
    print(f"{len(sets)} sets, {sum(len(s['c']) for s in sets.values())} card entries -> boosters/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
