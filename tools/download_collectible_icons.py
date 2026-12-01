"""Download official collectible material icons from promilia.wiki into v74-3 portraits dir."""
from __future__ import annotations

import hashlib
import json
import re
import time
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

DATA_DIR = Path(r"D:\Code\Project-SPECIALkibo\APAP-Release-exe-release-i1jegz56\out\gemini-recorded-follow-v74-3\ready\data")
PORTRAITS_DIR = DATA_DIR / "assets" / "map" / "portraits"
TABLES_DIR = DATA_DIR / "assets" / "map" / "official_tables"
ZIP_PATH = Path(r"D:\Code\Gemini\Tables3217420.zip")


def fetch_bytes(url: str) -> bytes | None:
    try:
        req = Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://promilia.wiki/"})
        with urlopen(req, timeout=15) as r:
            raw = r.read(1024 * 1024 + 1)
        if 0 < len(raw) <= 1024 * 1024 and (raw.startswith(b"\x89PNG\r\n\x1a\n") or (raw.startswith(b"RIFF") and raw[8:12] == b"WEBP")):
            return raw
    except Exception:
        return None
    return None


def main():
    # 1. Load promilia.wiki MapResourceLinkData
    txt = urlopen(Request("https://promilia.wiki/interactive-map/js/map-resource-link-data.js", headers={"User-Agent": "Mozilla/5.0"}), timeout=15).read().decode("utf-8", "ignore")
    by_name = json.loads(txt[txt.find("{"):txt.rfind("}") + 1]).get("byName", {})

    # 2. Extract name -> tex from Tables3217420.zip
    name_to_tex: dict[str, str] = {}
    with zipfile.ZipFile(ZIP_PATH) as zf:
        for fn in zf.namelist():
            low = fn.lower()
            if not low.endswith(".json"):
                continue
            if any(k in low for k in ("common_item", "food.json", "collection", "collect")):
                try:
                    doc = json.loads(zf.read(fn).decode("utf-8", "ignore"))
                    rows = doc.values() if isinstance(doc, dict) else doc
                    for row in rows:
                        if not isinstance(row, dict):
                            continue
                        nm = row.get("name") or row.get("itemName") or ""
                        if isinstance(nm, dict):
                            nm = nm.get("chs") or nm.get("zh") or ""
                        ic = row.get("icon") or row.get("iconPath") or ""
                        if isinstance(ic, list) and ic:
                            ic = ic[0]
                        if isinstance(nm, str) and nm and isinstance(ic, str) and ic:
                            tex = ic.split("/")[-1]
                            if not tex.endswith(".png"):
                                tex += ".png"
                            name_to_tex.setdefault(nm.strip(), tex)
                except Exception:
                    pass

    # Fallback aliases for generic tree/bush spawners -> matching wood/fiber icon
    alias_map = {
        "灌木": "纤维",
        "阔叶树": "原木",
        "无花果树": "原木",
        "巨大的蛋": "egg",
    }

    # Collect all unique names from both maps
    all_names: dict[str, str] = {}
    for m in ("sprout_valley", "felis"):
        for it in json.loads((TABLES_DIR / f"collectibles_{m}.json").read_text(encoding="utf-8")).get("items", []):
            all_names[it["name"]] = it["category"]

    manifest_path = PORTRAITS_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assets = manifest.setdefault("assets", {})

    icon_map: dict[str, str] = {}  # collectible display name -> portrait key
    downloaded = 0
    reused = 0
    failed = []

    for name in sorted(all_names):
        if name.startswith("spawner_"):
            continue
        if alias_map.get(name) == "egg":
            icon_map[name] = "egg"
            continue

        lookup = alias_map.get(name, name)
        norm = re.sub(r"^普通的?", "", lookup)
        tex = name_to_tex.get(lookup) or name_to_tex.get(norm)
        if not tex:
            for k, v in name_to_tex.items():
                if norm and (k == norm or (len(norm) >= 2 and norm in k and len(k) <= len(norm) + 3)):
                    tex = v
                    break

        candidate_urls = []
        if tex:
            base_tex = tex[:-4] if tex.lower().endswith(".png") else tex
            cap_tex = "Tex_" + base_tex[4:] if base_tex.lower().startswith("tex_") else base_tex
            candidate_urls.append((base_tex.lower(), f"https://promilia.wiki/media/cbt3/{cap_tex}.png"))
            candidate_urls.append((base_tex.lower(), f"https://promilia.wiki/media/cbt3/{base_tex}.png"))
            candidate_urls.append((base_tex.lower(), f"https://promilia.wiki/media/cbt3/{cap_tex}.webp"))

        # If not found via table or download fails, try promilia.wiki item page
        hit = by_name.get(lookup) or by_name.get(norm)
        raw = None
        chosen_key = None
        chosen_url = None

        for key_cand, url in candidate_urls:
            safe_key = re.sub(r"[^a-z0-9_]", "_", key_cand)
            if not safe_key.startswith("col_"):
                safe_key = "col_" + safe_key
            if safe_key in assets and (PORTRAITS_DIR / assets[safe_key]["path"]).is_file():
                chosen_key = safe_key
                reused += 1
                break
            data = fetch_bytes(url)
            if data:
                raw, chosen_key, chosen_url = data, safe_key, url
                break
            time.sleep(0.03)

        if not chosen_key and hit and hit.get("href"):
            try:
                page = urlopen(Request("https://promilia.wiki" + hit["href"], headers={"User-Agent": "Mozilla/5.0"}), timeout=15).read().decode("utf-8", "ignore")
                m_img = re.search(r'/media/cbt3/([A-Za-z0-9_]+\.(?:png|webp))', page)
                if m_img:
                    fname = m_img.group(1)
                    safe_key = "col_" + re.sub(r"[^a-z0-9_]", "_", fname.rsplit(".", 1)[0].lower())
                    if safe_key in assets and (PORTRAITS_DIR / assets[safe_key]["path"]).is_file():
                        chosen_key = safe_key
                        reused += 1
                    else:
                        url = f"https://promilia.wiki/media/cbt3/{fname}"
                        data = fetch_bytes(url)
                        if data:
                            raw, chosen_key, chosen_url = data, safe_key, url
            except Exception:
                pass

        if raw is not None and chosen_key:
            ext = ".png" if raw.startswith(b"\x89PNG\r\n\x1a\n") else ".webp"
            fname = chosen_key + ext
            (PORTRAITS_DIR / fname).write_bytes(raw)
            assets[chosen_key] = {
                "path": fname,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "media_type": "image/png" if ext == ".png" else "image/webp",
                "source_url": chosen_url,
            }
            icon_map[name] = chosen_key
            downloaded += 1
        elif chosen_key:
            icon_map[name] = chosen_key
        else:
            failed.append((name, all_names[name], tex))

    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (TABLES_DIR / "collectible_icon_map.json").write_text(json.dumps(icon_map, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE: mapped={len(icon_map)}/{len(all_names)} downloaded={downloaded} reused={reused} total_assets={len(assets)} failed={len(failed)}")
    if failed:
        print("Failed:", failed[:15])


if __name__ == "__main__":
    main()
