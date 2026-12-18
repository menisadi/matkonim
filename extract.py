"""Parse the WhatsApp export, fetch every recipe link, and write data/raw.json.

Recipe sites are read through schema.org Recipe data (recipe-scrapers), with a
plain-text fallback. Instagram/Facebook reels go through yt-dlp for the caption
and, when the caption is not a recipe, whisper-cli for a transcript.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
from bs4 import BeautifulSoup
from recipe_scrapers import scrape_html

ROOT = Path(__file__).parent
CACHE = ROOT / ".cache"
DATA = ROOT / "data"
IMG_DIR = ROOT / "docs" / "img"

WHISPER_DIR = Path.home() / ".local/share/whisper"
MODEL_HE = WHISPER_DIR / "ivrit-turbo/ggml-model.bin"
MODEL_OTHER = WHISPER_DIR / "large-v3-turbo/ggml-model.bin"
VAD_MODEL = WHISPER_DIR / "vad/ggml-silero-v6.2.0.bin"

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)
MSG_RE = re.compile(r"^(\d{2}/\d{2}/\d{4}), (\d{1,2}:\d{2}) - ([^:]+): (.*)$")
SYSTEM_RE = re.compile(r"^\d{2}/\d{2}/\d{4}, \d{1,2}:\d{2} - ")
URL_RE = re.compile(r"https?://\S+")
HEBREW_RE = re.compile(r"[֐-׿]")
SOCIAL_HOSTS = ("instagram.com", "facebook.com", "fb.watch")
NOTE_WINDOW = timedelta(minutes=10)
PAGE_TEXT_LIMIT = 12000


@dataclass
class Message:
    when: datetime
    sender: str
    text: str


@dataclass
class Entry:
    id: str
    kind: str  # "web" | "social" | "chat"
    date: str
    url: str | None = None
    notes: list[str] = field(default_factory=list)
    status: str = "pending"  # "ok" | "partial" | "failed"
    error: str | None = None
    title: str | None = None
    image: str | None = None
    site: str | None = None
    structured: dict[str, Any] | None = None  # from schema.org Recipe data
    caption: str | None = None
    transcript: str | None = None
    transcript_lang: str | None = None
    page_text: str | None = None
    chat_text: str | None = None


def parse_chat(path: Path) -> list[Message]:
    """Split the export into messages; continuation lines join the previous one."""
    messages: list[Message] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = MSG_RE.match(line)
        if m:
            date, time, sender, text = m.groups()
            when = datetime.strptime(f"{date} {time}", "%d/%m/%Y %H:%M")
            messages.append(Message(when, sender.strip(), text))
        elif SYSTEM_RE.match(line):
            messages.append(Message(datetime.min, "", ""))  # group event; skipped
        elif messages:
            messages[-1].text += "\n" + line
    return messages


def normalize_url(url: str) -> str:
    """Drop the fragment and tracking query so duplicate links match."""
    url = url.rstrip(".,)")
    parts = urlsplit(url)
    host = parts.netloc.lower()
    query = parts.query if parts.path.endswith((".php", "/watch")) else ""
    return urlunsplit((parts.scheme, host, parts.path, query, ""))


def short_id(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:10]


def build_entries(messages: list[Message]) -> list[Entry]:
    """Turn messages into recipe entries: one per unique link, plus typed recipes."""
    entries: dict[str, Entry] = {}
    last_link: tuple[Entry, datetime] | None = None
    for msg in messages:
        text = msg.text.strip()
        if not text or text == "<Media omitted>" or "end-to-end encrypted" in text:
            continue
        urls = URL_RE.findall(text)
        if urls:
            for raw in urls:
                url = normalize_url(raw)
                host = urlsplit(url).netloc
                kind = "social" if any(h in host for h in SOCIAL_HOSTS) else "web"
                key = short_id(url)
                if key not in entries:
                    entries[key] = Entry(
                        id=key, kind=kind, date=msg.when.date().isoformat(), url=url
                    )
                last_link = (entries[key], msg.when)
            extra = URL_RE.sub("", text).strip(" -")
            if extra and last_link:
                last_link[0].notes.append(extra)
            continue
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if len(lines) >= 3:
            key = short_id(text)
            entries[key] = Entry(
                id=key, kind="chat", date=msg.when.date().isoformat(), chat_text=text
            )
            last_link = None
        elif last_link and msg.when - last_link[1] <= NOTE_WINDOW:
            last_link[0].notes.append(text)
    return list(entries.values())


def cached(kind: str, key: str, suffix: str) -> Path:
    path = CACHE / kind / f"{key}{suffix}"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def fetch_web(entry: Entry, client: httpx.Client) -> None:
    assert entry.url
    html_path = cached("pages", entry.id, ".html")
    meta_path = cached("pages", entry.id, ".url")
    if html_path.exists():
        html = html_path.read_text(encoding="utf-8")
        final_url = meta_path.read_text().strip() if meta_path.exists() else entry.url
    else:
        try:
            resp = client.get(entry.url)
            resp.raise_for_status()
            html, final_url = resp.text, str(resp.url)
        except httpx.HTTPError:
            archived = fetch_archived(entry.url, client)
            if archived is None:
                raise
            html, final_url = archived
        html_path.write_text(html, encoding="utf-8")
        meta_path.write_text(final_url)

    entry.site = urlsplit(final_url).netloc.removeprefix("www.")
    soup = BeautifulSoup(html, "html.parser")
    og = {
        str(tag.get("property")): str(tag.get("content") or "")
        for tag in soup.find_all("meta", property=re.compile(r"^og:"))
    }
    title = og.get("og:title") or (soup.title.string if soup.title else None)
    entry.title = " ".join(title.split()) if title else None
    entry.image = og.get("og:image")

    try:
        scraper = scrape_html(html, org_url=final_url, supported_only=False)
        data = scraper.to_json()
    except Exception:  # noqa: BLE001 - any scraper failure means "no structured data"
        data = {}
    ingredients = data.get("ingredients") or []
    instructions = data.get("instructions_list") or []
    if ingredients:
        entry.structured = {
            k: data.get(k)
            for k in (
                "title",
                "ingredients",
                "instructions_list",
                "total_time",
                "yields",
                "category",
                "cuisine",
                "description",
            )
        }
        entry.title = data.get("title") or entry.title
        entry.image = data.get("image") or entry.image
        entry.status = "ok" if instructions else "partial"
    else:
        for tag in soup(
            ["script", "style", "nav", "header", "footer", "aside", "form"]
        ):
            tag.decompose()
        body = soup.find("article") or soup.find("main") or soup
        text = re.sub(r"\n\s*\n+", "\n", body.get_text("\n")).strip()
        entry.page_text = text[:PAGE_TEXT_LIMIT]
        entry.status = "partial" if text else "failed"


def fetch_archived(url: str, client: httpx.Client) -> tuple[str, str] | None:
    """Fallback for blocked or dead sites: the Wayback Machine's latest copy."""
    resp = client.get("https://archive.org/wayback/available", params={"url": url})
    snap = resp.json().get("archived_snapshots", {}).get("closest")
    if not snap or not snap.get("available"):
        return None
    raw = client.get(f"https://web.archive.org/web/{snap['timestamp']}id_/{url}")
    if raw.status_code != 200:
        return None
    return raw.text, url


def looks_like_recipe(text: str) -> bool:
    """A caption counts as a recipe when it has several quantity-like lines."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    qty = sum(
        1
        for ln in lines
        if re.search(
            r"\d|½|¼|חצי|רבע|כוס|כף|כפית|cup|tbsp|tsp|gram|גרם", ln, re.IGNORECASE
        )
    )
    return qty >= 4


def transcribe(entry: Entry) -> None:
    assert entry.url
    txt_path = cached("transcripts", entry.id, ".txt")
    lang_path = cached("transcripts", entry.id, ".lang")
    if txt_path.exists():
        entry.transcript = txt_path.read_text(encoding="utf-8")
        entry.transcript_lang = lang_path.read_text().strip()
        return
    with tempfile.TemporaryDirectory() as tmp:
        audio_tmpl = str(Path(tmp) / "audio.%(ext)s")
        subprocess.run(
            ["yt-dlp", "-q", "-f", "ba/b", "-o", audio_tmpl, entry.url],
            check=True,
            capture_output=True,
        )
        audio = next(Path(tmp).glob("audio.*"))
        wav = Path(tmp) / "audio16k.wav"
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-i", str(audio)]
            + ["-ar", "16000", "-ac", "1", str(wav)],
            check=True,
        )
        hebrew_caption = bool(HEBREW_RE.search(entry.caption or ""))
        lang = "he" if hebrew_caption else detect_language(wav)
        model = MODEL_HE if lang == "he" else MODEL_OTHER
        out = subprocess.run(
            ["whisper-cli", "-np", "-nt", "-l", lang, "-m", str(model)]
            + ["--vad", "-vm", str(VAD_MODEL), "-f", str(wav)],
            check=True,
            capture_output=True,
            text=True,
        )
    entry.transcript = out.stdout.strip()
    entry.transcript_lang = lang
    txt_path.write_text(entry.transcript, encoding="utf-8")
    lang_path.write_text(lang)


def detect_language(wav: Path) -> str:
    out = subprocess.run(
        ["whisper-cli", "-dl", "-l", "auto", "-m", str(MODEL_OTHER), "-f", str(wav)],
        check=False,
        capture_output=True,
        text=True,
    )
    m = re.search(r"auto-detected language: (\w+)", out.stderr + out.stdout)
    return m.group(1) if m else "en"


def fetch_social(entry: Entry, client: httpx.Client, transcribe_audio: bool) -> None:
    assert entry.url
    info_path = cached("social", entry.id, ".json")
    if info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
    else:
        out = subprocess.run(
            ["yt-dlp", "-J", "--skip-download", "--no-playlist", entry.url],
            check=False,
            capture_output=True,
            text=True,
        )
        if out.returncode != 0:
            raise RuntimeError(out.stderr.strip().splitlines()[-1])
        info = json.loads(out.stdout)
        if info.get("_type") == "playlist" and info.get("entries"):
            info = {**info["entries"][0], "description": info.get("description")}
        keep = ("title", "description", "thumbnail", "uploader", "channel")
        info = {k: info.get(k) for k in keep}
        info_path.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")

    entry.site = urlsplit(entry.url).netloc.removeprefix("www.")
    entry.caption = (info.get("description") or "").strip() or None
    entry.title = info.get("title")
    if thumb := info.get("thumbnail"):
        entry.image = save_thumbnail(entry.id, thumb, client)

    if entry.caption and looks_like_recipe(entry.caption):
        entry.status = "ok"
        return
    if transcribe_audio:
        transcribe(entry)
    has_text = bool(entry.caption or entry.transcript)
    entry.status = "partial" if has_text else "failed"


def save_thumbnail(entry_id: str, url: str, client: httpx.Client) -> str | None:
    """Social thumbnail URLs expire, so keep a local copy for the site."""
    path = IMG_DIR / f"{entry_id}.jpg"
    if not path.exists():
        try:
            resp = client.get(url)
            resp.raise_for_status()
        except httpx.HTTPError:
            return None
        IMG_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(resp.content)
    return f"img/{path.name}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chat", type=Path, help="WhatsApp export .txt")
    parser.add_argument("--ids", nargs="*", help="only process these entry ids")
    parser.add_argument("--list", action="store_true", help="list entries and exit")
    parser.add_argument(
        "--no-transcribe", action="store_true", help="skip reel transcription"
    )
    parser.add_argument(
        "--retry-failed", action="store_true", help="retry failed entries in raw.json"
    )
    args = parser.parse_args()

    entries = build_entries(parse_chat(args.chat))
    if args.list:
        for e in entries:
            print(
                e.id,
                e.kind,
                e.date,
                e.url or (e.chat_text or "")[:40].replace("\n", " "),
            )
        print(f"{len(entries)} entries", file=sys.stderr)
        return
    previous: dict[str, dict[str, Any]] = {}
    raw_path = DATA / "raw.json"
    if args.retry_failed and raw_path.exists():
        previous = {e["id"]: e for e in json.loads(raw_path.read_text("utf-8"))}
        args.ids = [i for i, e in previous.items() if e["status"] == "failed"]
    if args.ids:
        entries = [e for e in entries if e.id in set(args.ids)]

    headers = {"User-Agent": UA, "Accept-Language": "he,en;q=0.8"}
    with httpx.Client(headers=headers, follow_redirects=True, timeout=30) as client:
        for i, entry in enumerate(entries, 1):
            label = entry.url or "chat message"
            print(f"[{i}/{len(entries)}] {entry.kind} {label[:90]}", file=sys.stderr)
            try:
                if entry.kind == "web":
                    fetch_web(entry, client)
                elif entry.kind == "social":
                    fetch_social(entry, client, not args.no_transcribe)
                else:
                    entry.status = "ok"
            except Exception as exc:  # noqa: BLE001 - record and keep going
                entry.status = "failed"
                entry.error = f"{type(exc).__name__}: {exc}"[:300]
                print(f"    failed: {entry.error}", file=sys.stderr)

    DATA.mkdir(exist_ok=True)
    results = [asdict(e) for e in entries]
    if previous:  # merge retried entries back into the full list
        previous.update({r["id"]: r for r in results})
        results = list(previous.values())
    out = DATA / ("raw.sample.json" if args.ids and not previous else "raw.json")
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    counts: dict[str, int] = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"wrote {out}: {counts}", file=sys.stderr)


if __name__ == "__main__":
    main()
