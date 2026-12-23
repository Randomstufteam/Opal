"""License scan of Opal Image's training photos (user, 2026-11-15: drop anything that could be someone else's).
  python scan_photos.py     reads data/opal_image/sources.json, writes data/opal_image/audit.json (every photo, verdict + why)
                            and data/opal_image/rejected.json (the photo links image_prep.py must not use again)
Checks per photo: (1) its live Flickr license, via Flickr's public oEmbed lookup; (2) signs it was posted by someone else
(camera's artist/copyright name differs from the Flickr account, stock-site or copyright words); (3) other people's
artwork in the frame (paintings, posters, screens, characters...), from its caption."""
import json, os, re, time, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

SRC = "CaptionEmporium/flickr-megalith-10m-internvl2-multi-caption"
# not 8 (US Government work): public domain only inside the US, and Opal is for everyone (user, 2026-11-15)
OK = {"7": "No known copyright restrictions", "9": "CC0", "10": "Public Domain Mark"}
STOCK = re.compile(r"getty|shutterstock|alamy|istock|dreamstime|123rf|depositphotos|adobe ?stock|stock ?photo|watermark|©|\(c\)|"
                   r"copyright|all rights reserved|reuters|associated press|\bafp\b|\bepa\b", re.I)
ART = re.compile(r"\b(paintings?|murals?|graffiti|artworks?|art pieces?|posters?|billboards?|advertisements?|adverts?|book covers?|"
                 r"albums?|comics?|cartoons?|anime|movies?|films?|television|tv|screens?|screenshots?|monitors?|characters?|"
                 r"mascots?|disney|mickey|lego|pok[eé]mon|marvel|superheroe?s?|cosplay|costumes?|statues?|sculptures?|"
                 r"photographs? of (a )?photographs?|framed (photo|picture|print)s?|prints?)\b", re.I)
SOFTWARE = re.compile(r"picasa|photoshop|lightroom|windows|camera|unknown|^none$|^-+$", re.I)
words = lambda s: {w for w in re.findall(r"[a-z0-9]{3,}", s.lower())}


def oembed(page):
    u = "https://www.flickr.com/services/oembed/?format=json&url=" + urllib.parse.quote(page, safe="")
    for i in range(4):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "OpalImagePrep/1.0"}), timeout=30))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return {"error": "no longer on Flickr"}
            time.sleep(2 ** i)
        except Exception:
            time.sleep(2 ** i)
    return {"error": "lookup failed"}


def problems(info, exif, caption):
    """Why this photo can't be used ([] = fine). info: oEmbed reply; exif: dict; caption: text."""
    if "error" in info:
        return [info["error"]]
    why = []
    if str(info.get("license_id")) not in OK:
        why.append(f"license is now {info.get('license') or 'unknown'}")
    names = " ".join(str(exif.get(k) or "") for k in ("Image Artist", "Image Copyright"))
    if names.strip() and not SOFTWARE.search(names.strip()):
        if not words(names) & (words(info.get("author_name", "")) | words(info.get("author_url", ""))):
            why.append(f"camera says {names.strip()!r}, posted by {info.get('author_name')!r}")
    for text, where in ((names, "camera data"), (info.get("title", ""), "title"), (caption, "caption")):
        if where != "camera data" or not why:                  # a mismatched name was already reported
            if m := STOCK.search(text or ""):
                why.append(f"{where} mentions {m.group(0)!r}")
    if m := ART.search(caption or ""):
        why.append(f"may show someone else's work ({m.group(0)!r})")
    return why


def meta(urls, rows=1_500_000):
    """url_highres -> (Flickr page, exif dict, short caption), read from the caption set image_prep.py picked from."""
    from datasets import load_dataset
    out = {}
    for i, r in enumerate(load_dataset(SRC, streaming=True, split="train",
                                       columns=["url_highres", "url_source", "exif", "caption_internlm2_short"])):
        if i >= rows or len(out) == len(urls):
            break
        if r["url_highres"] in urls:
            try:
                ex = json.loads(r["exif"] or "{}")
            except ValueError:
                ex = {}
            out[r["url_highres"]] = (r["url_source"], ex, r["caption_internlm2_short"] or "")
    return out


if __name__ == "__main__":
    assert problems({"license_id": 9, "author_name": "Jane Doe"}, {"Image Artist": "Jane Doe"}, "a dog on grass") == []
    assert problems({"license_id": 4, "author_name": "x"}, {}, "")[0].startswith("license is now")
    assert problems({"license_id": 9, "author_name": "bob"}, {"Image Artist": "Alice Smith"}, "")
    assert problems({"license_id": 9, "author_name": "bob"}, {}, "a mural on a wall")
    D = "data/opal_image"
    urls = json.load(open(f"{D}/sources.json"))
    print(f"reading {len(urls):,} photos' camera data and captions...", flush=True)
    m = meta(set(urls))
    with ThreadPoolExecutor(8) as pool:
        infos = list(pool.map(lambda u: oembed(m[u][0]) if u in m else {"error": "not in the caption set"}, urls))
    audit = []
    for i, (u, info) in enumerate(zip(urls, infos)):
        page, ex, cap = m.get(u, ("", {}, ""))
        audit.append({"pic": f"{i:05d}.jpg", "url": u, "page": page, "license": info.get("license"),
                      "author": info.get("author_name"), "problems": problems(info, ex, cap)})
    json.dump(audit, open(f"{D}/audit.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    bad = [a["url"] for a in audit if a["problems"]]
    old = json.load(open(f"{D}/rejected.json")) if os.path.exists(f"{D}/rejected.json") else []
    json.dump(sorted(set(bad) | set(old)), open(f"{D}/rejected.json", "w"))   # kept across reruns of image_prep.py
    from collections import Counter
    print(f"{len(audit) - len(bad):,} of {len(audit):,} photos pass; {len(bad):,} rejected")
    print(Counter(p.split(" (")[0].split(" '")[0].split(",")[0] for a in audit for p in a["problems"]).most_common(15))
    print(Counter(a["license"] for a in audit if not a["problems"]))
    raise SystemExit(2 if bad else 0)                          # 2: rerun image_prep.py --download-only to replace them
