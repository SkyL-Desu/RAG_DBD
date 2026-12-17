"""Скачивает перки и персонажей Dead by Daylight и сохраняет documents.json."""
import html
import json
import re
from pathlib import Path

import requests

API = "https://dbd.tricky.lol/api/"


def load(name):
    """Берёт локальный raw_<name>.json, а если его нет, скачивает."""
    path = Path(f"raw_{name}.json")
    if not path.exists():
        r = requests.get(API + name, headers={"User-Agent": "dbd-rag-study"}, timeout=30)
        r.raise_for_status()
        r.json()  # проверяем, что пришёл JSON, а не страница защиты
        path.write_text(r.text, encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def clean(text, tunables=None):
    values = {k.lower(): v for k, v in (tunables or {}).items()}

    def fill(m):
        found = values.get(m.group(1).lower())
        return "/".join(map(str, found)) if found else m.group(0)

    text = re.sub(r"\{Tunable\.(?:[^{}.]+\.)*([^{}.]+)\}", fill, text or "")
    text = re.sub(r"\{Keyword\.([^{}]+)\}", r"\1", text)
    text = re.sub(r"\{Input\.[^{}]+\}", "the action button", text)
    text = re.sub(r"\{Tunable\.[^{}]+\}", "(unknown value)", text)
    text = re.sub(r"</?(?:br|li|ul|ol|p)\b[^>]*>", " ", text)
    text = re.sub(r"<[^>]+>", "", text)
    return " ".join(html.unescape(text).split())


def main():
    characters = load("characters")
    perks = load("perks")
    docs, no_owner = [], 0

    for key, p in perks.items():
        owner_id = p.get("character")
        owner = characters.get(str(owner_id), {}).get("name")
        if owner is None and owner_id is not None:
            no_owner += 1
        owner = owner or "общий или неизвестен"
        role = p.get("role", "")
        text = (f"Perk: {p['name']}. Role: {role}. Owner: {owner}. "
                f"Effect: {clean(p.get('description'), p.get('tunables'))}")
        docs.append({"id": f"perk_{key}", "text": text,
                     "metadata": {"type": "perk", "role": role,
                                  "name": p["name"], "owner": owner}})

    for key, c in characters.items():
        role = c.get("role", "")
        own = [p["name"] for p in perks.values() if str(p.get("character")) == key]
        text = (f"Character: {c['name']}. Role: {role}. "
                f"Perks: {', '.join(own)}. "
                f"Bio: {clean(c.get('bio'))} {clean(c.get('story'))}")
        docs.append({"id": f"char_{key}", "text": text,
                     "metadata": {"type": "character", "role": role,
                                  "name": c["name"], "owner": c["name"]}})

    Path("documents.json").write_text(
        json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")
    bad = [m for d in docs for m in re.findall(r"\{[^{}]*\}", d["text"])]
    left = sum(bool(re.search(r"\{[^{}]*\}", d["text"])) for d in docs)
    print(f"Перков: {len(perks)}, персонажей: {len(characters)}")
    print(f"Перков без найденного владельца: {no_owner}, "
          f"документов с плейсхолдерами: {left}")
    if bad:
        print("Примеры:", sorted(set(bad))[:10])


if __name__ == "__main__":
    main()
