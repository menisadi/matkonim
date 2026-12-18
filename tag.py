"""Tag and structure recipes from data/raw.json with Claude (via `claude -p`).

Writes docs/recipes.json for the static site. Results are cached per entry in
.cache/tags, so re-runs only send new or changed entries.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import unquote

ROOT = Path(__file__).parent
CACHE = ROOT / ".cache" / "tags"
OUT = ROOT / "docs" / "recipes.json"

CATEGORIES = [
    "dessert",
    "cookies",
    "cake",
    "bread_pastry",
    "breakfast",
    "main",
    "side",
    "salad",
    "soup",
    "snack",
    "drink",
    "sauce_spread",
    "other",
]
TAGS = [
    "vegan",
    "vegetarian",
    "gluten_free",
    "sugar_free",
    "high_protein",
    "no_bake",
    "quick",
    "kid_friendly",
    "healthy",
]
KOSHER = ["parve", "dairy", "meat", "unknown"]

SCHEMA = {
    "type": "object",
    "properties": {
        "recipes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "is_recipe": {"type": "boolean"},
                    "title": {"type": "string"},
                    "summary": {"type": "string"},
                    "category": {"type": "string", "enum": CATEGORIES},
                    "kosher": {"type": "string", "enum": KOSHER},
                    "tags": {
                        "type": "array",
                        "items": {"type": "string", "enum": TAGS},
                    },
                    "key_ingredients": {"type": "array", "items": {"type": "string"}},
                    "ingredients": {"type": "array", "items": {"type": "string"}},
                    "steps": {"type": "array", "items": {"type": "string"}},
                    "complete": {"type": "boolean"},
                },
                "required": [
                    "id",
                    "is_recipe",
                    "title",
                    "summary",
                    "category",
                    "kosher",
                    "tags",
                    "key_ingredients",
                    "ingredients",
                    "steps",
                    "complete",
                ],
            },
        }
    },
    "required": ["recipes"],
}

PROMPT = """You organize a family's saved recipes. Each input item is one saved link or
chat message: it may have scraped recipe data, a web page's text, a social-media
caption, a speech transcript of a video, or a recipe typed into a chat. Notes are
the saver's own comments. Return one output item per input item, same id.

For each item:
- is_recipe: false only if there is clearly no recipe content at all.
- title: a short dish name, in the language of the source (Hebrew stays Hebrew).
- summary: one short sentence describing the dish, in Hebrew.
- category: the best single fit.
- kosher: "parve" if no meat and no dairy ingredients (eggs and fish are parve),
  "dairy" if any milk/butter/cheese/yogurt/cream (incl. Greek yogurt, whey/protein
  powder unless stated plant-based), "meat" if any meat/poultry. "unknown" only if
  ingredients are not known.
- tags: only those that clearly apply. vegan = no animal products at all
  (honey is not vegan). vegetarian = no meat/fish. gluten_free = no wheat, barley,
  rye, regular flour, bread crumbs, regular pasta; oats count as gluten free only
  if the recipe says gluten-free oats, otherwise do not tag gluten_free when oats
  are used. sugar_free = no added refined sugar (fruit, dates, honey, maple are
  fine). quick = about 30 minutes or less. healthy = the source presents it as a
  healthy/light option.
- key_ingredients: 2-5 main ingredients as short words, in Hebrew.
- ingredients / steps: if the item has "structured" data, return empty lists
  (it is already known). Otherwise extract them from the text, keeping the source
  language and quantities. For transcripts, write clean concise lines.
- complete: true if quantities and steps are both known (from any source).
- link_only items could not be fetched: infer title (in the URL's language,
  readable, not a slug), category and summary from the URL and notes; leave tags
  empty unless the URL states them (e.g. "vegan", "gluten-free"); kosher "unknown";
  no ingredients/steps; is_recipe true; complete false. If the URL says nothing
  about the dish, title it with the site name.
"""


def entry_payload(e: dict[str, Any]) -> dict[str, Any]:
    keys = ("id", "title", "notes", "structured", "caption", "transcript")
    item = {k: e[k] for k in keys if e.get(k)}
    if e.get("page_text"):
        item["page_text"] = e["page_text"]
    if e.get("chat_text"):
        item["chat_text"] = e["chat_text"]
    if e["status"] == "failed" and e.get("url"):
        item["link_only"] = unquote(e["url"])
    return item


def payload_hash(item: dict[str, Any]) -> str:
    raw = json.dumps(item, ensure_ascii=False, sort_keys=True) + PROMPT
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def run_batch(items: list[dict[str, Any]], model: str) -> list[dict[str, Any]]:
    prompt = "Input items:\n" + json.dumps(items, ensure_ascii=False, indent=1)
    cmd = ["claude", "-p", "--model", model, "--tools", "", "--strict-mcp-config"]
    cmd += ["--no-session-persistence", "--setting-sources", ""]
    cmd += ["--system-prompt", PROMPT, "--output-format", "json"]
    cmd += ["--json-schema", json.dumps(SCHEMA)]
    with tempfile.TemporaryDirectory() as tmp:  # neutral cwd: no project context
        out = subprocess.run(
            cmd,
            check=False,
            input=prompt,
            capture_output=True,
            text=True,
            cwd=tmp,
            timeout=600,
        )
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip() or out.stdout[:500])
    result = json.loads(out.stdout)
    if result.get("is_error") or "structured_output" not in result:
        raise RuntimeError(str(result.get("result"))[:500])
    return result["structured_output"]["recipes"]


def merge(e: dict[str, Any], t: dict[str, Any] | None) -> dict[str, Any]:
    s = e.get("structured") or {}
    t = t or {}
    return {
        "id": e["id"],
        "date": e["date"],
        "url": e.get("url"),
        "site": e.get("site") or ("WhatsApp" if e["kind"] == "chat" else None),
        "kind": e["kind"],
        "image": e.get("image"),
        "notes": e.get("notes") or [],
        "title": t.get("title") or e.get("title") or s.get("title") or "ללא שם",
        "summary": t.get("summary", ""),
        "category": t.get("category", "other"),
        "kosher": t.get("kosher", "unknown"),
        "tags": t.get("tags", []),
        "key_ingredients": t.get("key_ingredients", []),
        "ingredients": s.get("ingredients") or t.get("ingredients", []),
        "steps": s.get("instructions_list") or t.get("steps", []),
        "total_time": s.get("total_time"),
        "yields": s.get("yields"),
        "complete": bool(s.get("ingredients") and s.get("instructions_list"))
        or t.get("complete", False),
        "extracted": e["status"] != "failed",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, nargs="?", default=ROOT / "data/raw.json")
    parser.add_argument("--model", default="haiku")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    entries = json.loads(args.raw.read_text(encoding="utf-8"))
    CACHE.mkdir(parents=True, exist_ok=True)

    def cache_path(e: dict[str, Any]) -> Path:
        return CACHE / f"{e['id']}-{payload_hash(entry_payload(e))}.json"

    def work(batch: list[dict[str, Any]]) -> None:
        try:
            results = run_batch([entry_payload(e) for e in batch], args.model)
        except Exception as exc:  # noqa: BLE001 - report, other batches go on
            print(f"batch failed ({batch[0]['id']}…): {exc}", file=sys.stderr)
            return
        by_id = {r["id"]: r for r in results}
        for e in batch:
            if e["id"] in by_id:
                cache_path(e).write_text(
                    json.dumps(by_id[e["id"]], ensure_ascii=False), encoding="utf-8"
                )
        print(f"tagged {len(by_id)}/{len(batch)}", file=sys.stderr)

    for attempt in range(3):  # retry entries a batch failed or dropped
        todo = [e for e in entries if not cache_path(e).exists()]
        if not todo:
            break
        size = args.batch_size if attempt == 0 else 2
        batches = [todo[i : i + size] for i in range(0, len(todo), size)]
        print(f"{len(todo)} entries to tag in {len(batches)} batches", file=sys.stderr)
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(work, batches))

    recipes = []
    for e in entries:
        path = cache_path(e)
        tags = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        recipes.append(merge(e, tags))
    recipes.sort(key=lambda r: r["date"], reverse=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(recipes, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    missing = sum(1 for e in entries if not cache_path(e).exists())
    print(
        f"wrote {args.out} ({len(recipes)} recipes, {missing} untagged)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
