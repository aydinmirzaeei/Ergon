from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from dotenv import load_dotenv


from mutagen import File as MutagenFile
from mutagen.id3 import ID3, ID3NoHeaderError
from openai import OpenAI
from openai import APIConnectionError, APITimeoutError, RateLimitError, APIStatusError

LOGGER = logging.getLogger("music_tag_corrector")

SUPPORTED_EXTENSIONS = {
    ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".wav", ".wma", ".aiff",
}

# Bump this whenever the prompt template changes so stale cache entries
# (produced by a different prompt) are treated as misses, not reused.
PROMPT_VERSION = "batch-1"

# Bump when the on-disk cache file format changes incompatibly.
CACHE_FORMAT_VERSION = 1

DEFAULT_CACHE_PATH = Path.home() / ".music-tagger-cache.json"

# Rough heuristic for estimating prompt size when no tokenizer is available.
CHARS_PER_TOKEN = 4

# Substrings that suggest an API failure was caused by an over-long prompt.
_CONTEXT_ERROR_HINTS = ("context", "token", "length", "too large", "maximum")

# Edit this template to tune how the model interprets your collection.
PROMPT_TEMPLATE = """You are an expert music metadata editor.
Return one JSON object only, with exactly these string-valued keys:
title, artist, album, album_artist, track_number, disc_number, date, genre, comment.

Correct the metadata using the existing tags and filename as evidence.
Prefer the most likely canonical release metadata, but do not invent facts.
Keep track_number and disc_number in their existing conventional form (for
example "3" or "3/12"). Keep dates as YYYY or YYYY-MM-DD when possible.
If a value cannot be determined confidently, return an empty string for it.
Do not add markdown or explanations.

Filename: {filename}
Existing metadata:
{metadata_json}
"""

# Batch prompt: the model must return a JSON array with one object per file,
# each tagged with the "id" it received. Field names intentionally match the
# single-file template (TAG_FIELDS) so both paths share validation code.
BATCH_PROMPT_TEMPLATE = """You are an expert music metadata editor.
You are given {count} audio file(s), each identified by an "id", a filename,
and its existing metadata.

Return a single JSON array with exactly {count} objects, one per input file,
each shaped like this example:

[
  {{"id": "0", "title": "...", "artist": "...", "album": "...", "album_artist": "...", "track_number": "1", "disc_number": "1", "date": "2020", "genre": "...", "comment": ""}},
  ...
]

Rules:
- Return ONLY the raw JSON array. No prose, no explanations, no markdown fences.
- Every object must repeat the "id" string of its input file, unchanged.
- Correct the metadata using the existing tags and filename as evidence.
- Prefer the most likely canonical release metadata, but do not invent facts.
- Keep track_number and disc_number in their existing conventional form (for
  example "3" or "3/12"). Keep dates as YYYY or YYYY-MM-DD when possible.
- If a value cannot be determined confidently, return an empty string for it.

Files:
{files_json}
"""

TAG_FIELDS = (
    "title", "artist", "album", "album_artist", "track_number",
    "disc_number", "date", "genre", "comment",
)

# Mutagen's easy tag keys are deliberately used for cross-container support.
# Several formats expose aliases; these are the canonical easy keys.
EASY_KEY_MAP = {
    "title": "title",
    "artist": "artist",
    "album": "album",
    "album_artist": "albumartist",
    "track_number": "tracknumber",
    "disc_number": "discnumber",
    "date": "date",
    "genre": "genre",
    "comment": "comment",
}


@dataclass
class FileResult:
    path: Path
    status: str
    old_tags: dict[str, str] | None = None
    new_tags: dict[str, str] | None = None
    message: str = ""
    # Provenance of the metadata: "llm", "in-run-duplicate",
    # "persistent-cache", or "" when no correction was produced.
    source: str = ""

    @property
    def changes(self) -> dict[str, tuple[str, str]]:
        if self.old_tags is None or self.new_tags is None:
            return {}
        return {
            key: (self.old_tags.get(key, ""), self.new_tags.get(key, ""))
            for key in TAG_FIELDS
            if self.old_tags.get(key, "") != self.new_tags.get(key, "")
        }


@dataclass
class TagQuery:
    """One file queued for LLM correction, plus its deduplication key."""
    path: Path
    index: int  # 1-based position in the scanned file list
    tags: dict[str, str]
    cache_key: str


@dataclass
class RunStats:
    """Counters reported in the final summary."""
    llm_requests: int = 0
    cache_hits_persistent: int = 0
    cache_hits_in_run: int = 0
    batches_split: int = 0
    cache_entries_written: int = 0


def configure_logging(verbose: bool) -> None:
    """Configure concise console logging."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )


def scan_music_files(directory: Path) -> list[Path]:
    """Recursively find supported music files in deterministic order."""
    return sorted(
        (p for p in directory.rglob("*")
         if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS),
        key=lambda p: str(p).casefold(),
    )


def _string_value(value: Any) -> str:
    """Normalize Mutagen tag values to a displayable string."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return "; ".join(str(item) for item in value if item is not None)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _read_id3_fallback(path: Path) -> dict[str, str]:
    """Read common ID3 frames when easy=True is unavailable."""
    try:
        tags = ID3(path)
    except (ID3NoHeaderError, OSError):
        return {}
    frame_map = {
        "title": "TIT2",
        "artist": "TPE1",
        "album": "TALB",
        "album_artist": "TPE2",
        "track_number": "TRCK",
        "disc_number": "TPOS",
        "date": "TDRC",
        "genre": "TCON",
        "comment": "COMM",
    }
    output: dict[str, str] = {}
    for field, frame_id in frame_map.items():
        frames = tags.getall(frame_id)
        if frames:
            if field == "comment":
                output[field] = "; ".join(
                    str(frame.text[0]) for frame in frames if frame.text
                )
            else:
                output[field] = _string_value(frames[0].text)
    return output


def read_tags(path: Path) -> tuple[Any, dict[str, str]]:
    """Load a file with Mutagen and return its handle plus normalized tags."""
    audio = MutagenFile(path, easy=True)
    if audio is None:
        raise ValueError("Mutagen could not identify this audio format")

    raw_tags = audio.tags or {}
    values: dict[str, str] = {}
    for field, key in EASY_KEY_MAP.items():
        value = raw_tags.get(key) if hasattr(raw_tags, "get") else None
        values[field] = _string_value(value)

    if path.suffix.lower() == ".mp3" and not any(values.values()):
        values.update(_read_id3_fallback(path))
    return audio, values


def make_cache_key(filename: str, tags: dict[str, str]) -> str:
    """Stable hash over the normalized tags plus the filename.

    Files with identical tags and name (duplicates, compilations, ...) map to
    the same key so the LLM is queried only once per distinct input.
    """
    payload = json.dumps(
        {"filename": filename, "tags": tags},
        sort_keys=True, ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _extract_json(text: str) -> dict[str, Any]:
    """Parse model output, tolerating common markdown fences and surrounding text."""
    candidate = text.strip()
    candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
    candidate = re.sub(r"\s*```$", "", candidate)
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("LLM response did not contain a JSON object")
        parsed = json.loads(candidate[start:end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("LLM response must be a JSON object")
    return parsed


def _extract_json_array(text: str) -> list[Any]:
    """Parse model output as a JSON array, tolerating fences and stray text."""
    candidate = text.strip()
    candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
    candidate = re.sub(r"\s*```$", "", candidate)
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        start, end = candidate.find("["), candidate.rfind("]")
        if start < 0 or end <= start:
            raise ValueError("LLM response did not contain a JSON array")
        parsed = json.loads(candidate[start:end + 1])
    if not isinstance(parsed, list):
        raise ValueError("LLM response must be a JSON array")
    return parsed


def _validate_tags(raw: dict[str, Any],
                   existing: dict[str, str]) -> dict[str, str]:
    """Coerce one raw LLM object into normalized tag strings.

    Shared by the single-file and batch paths. Missing or non-scalar values
    fall back to the existing tag so the model can never erase metadata.
    """
    corrected: dict[str, str] = {}
    for field in TAG_FIELDS:
        value = raw.get(field)
        if value is None:
            corrected[field] = existing.get(field, "")
        elif isinstance(value, (str, int, float)):
            normalized = str(value).strip()
            # Empty model output never erases an existing tag.
            corrected[field] = normalized or existing.get(field, "")
        else:
            LOGGER.warning(
                "Ignoring non-scalar LLM value for field %s", field
            )
            corrected[field] = existing.get(field, "")
    return corrected


def _is_context_error(exc: BaseException) -> bool:
    """Heuristic: does this API failure look like an over-long prompt?"""
    text = str(exc).casefold()
    return any(hint in text for hint in _CONTEXT_ERROR_HINTS)


class Cache:
    """Persistent, atomic, model/prompt-version-aware result cache.

    Entries are keyed by the file's cache key and stamped with the model and
    prompt version that produced them; entries from a different model or
    prompt version are ignored (treated as misses) but kept on disk.
    """

    def __init__(
        self,
        path: Path,
        *,
        read_enabled: bool = True,
        write_enabled: bool = True,
        model: str = "",
        prompt_version: str = PROMPT_VERSION,
    ) -> None:
        self.path = path
        self.read_enabled = read_enabled
        self.write_enabled = write_enabled
        self.model = model
        self.prompt_version = prompt_version
        self.hits = 0
        self.added = 0
        self._data: dict[str, Any] = {
            "version": CACHE_FORMAT_VERSION,
            "entries": {},
        }
        self._dirty = False
        if read_enabled:
            self._load()

    def _load(self) -> None:
        """Load the cache file, ignoring anything unreadable or incompatible."""
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, json.JSONDecodeError) as exc:
            LOGGER.warning(
                "Cache file %s is unreadable (%s); starting fresh.",
                self.path, exc,
            )
            return
        if not isinstance(raw, dict) or raw.get("version") != CACHE_FORMAT_VERSION:
            LOGGER.info(
                "Cache file %s has an incompatible version; ignoring its entries.",
                self.path,
            )
            return
        entries = raw.get("entries")
        if isinstance(entries, dict):
            self._data["entries"] = entries

    def get(self, key: str) -> dict[str, str] | None:
        """Return cached tags for a key, or None on miss / version mismatch."""
        if not self.read_enabled:
            return None
        entry = self._data["entries"].get(key)
        if not isinstance(entry, dict):
            return None
        if (entry.get("model") != self.model
                or entry.get("prompt_version") != self.prompt_version):
            return None
        tags = entry.get("tags")
        if not isinstance(tags, dict):
            return None
        self.hits += 1
        return {field: str(tags.get(field, "") or "") for field in TAG_FIELDS}

    def put(self, key: str, tags: dict[str, str]) -> None:
        """Queue a new entry; it is persisted by save()."""
        if not self.write_enabled:
            return
        if key not in self._data["entries"]:
            self.added += 1
        self._data["entries"][key] = {
            "version": CACHE_FORMAT_VERSION,
            "model": self.model,
            "prompt_version": self.prompt_version,
            "tags": {field: tags.get(field, "") for field in TAG_FIELDS},
        }
        self._dirty = True

    def save(self) -> None:
        """Atomically persist the cache (temp file + rename)."""
        if not self._dirty:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{self.path.name}.", suffix=".tmp",
                dir=str(self.path.parent),
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(self._data, handle, ensure_ascii=False, indent=1)
                    handle.write("\n")
                os.replace(tmp_name, self.path)
            except BaseException:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
            self._dirty = False
            LOGGER.info("Cache written: %s", self.path)
        except OSError as exc:
            LOGGER.warning("Could not write cache %s: %s", self.path, exc)

    @staticmethod
    def clear(path: Path) -> bool:
        """Delete the cache file; True if a file was removed."""
        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return False
        except OSError as exc:
            LOGGER.warning("Could not remove cache file %s: %s", path, exc)
            return False


class BatchLLMClient:
    """OpenAI-compatible client with single-file and batched correction.

    Batch requests ask for a JSON array keyed by per-file ids. The client
    parses the response defensively: missing, duplicated, or unexpected ids
    cause a per-file fallback for the affected files, and batches that are
    too large are split in half and retried.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 45.0,
        retries: int = 1,
        max_batch_tokens: int | None = None,
        prompt_version: str = PROMPT_VERSION,
    ) -> None:
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key or "not-needed",
            timeout=timeout,
            max_retries=0,
        )
        self.model = model
        self.retries = retries
        self.max_batch_tokens = max_batch_tokens
        self.prompt_version = prompt_version
        self.requests_made = 0
        self.batches_split = 0

    # -- prompt construction ---------------------------------------------

    def _build_batch_prompt(self, queries: list[TagQuery]) -> str:
        payload = [
            {"id": str(i), "filename": q.path.name, "metadata": q.tags}
            for i, q in enumerate(queries)
        ]
        return BATCH_PROMPT_TEMPLATE.format(
            count=len(queries),
            files_json=json.dumps(payload, ensure_ascii=False, indent=1),
        )

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Character-count heuristic (~4 chars per token)."""
        return max(1, len(text) // CHARS_PER_TOKEN)

    # -- low-level request -------------------------------------------------

    def _chat(self, prompt: str, *, json_object: bool) -> str:
        """Send one chat-completions request with retries; return the content."""
        self.requests_made += 1
        system = (
            "Return valid JSON only. Never include markdown."
            if json_object else
            "Return only a valid JSON array. Never include markdown or prose."
        )
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                if json_object:
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": system},
                            {"role": "user", "content": prompt},
                        ],
                        temperature=0.1,
                        response_format={"type": "json_object"},
                    )
                else:
                    # Batch responses are JSON arrays; not every server
                    # accepts response_format={"type": "json_object"} for
                    # arrays, so we rely on the prompt plus defensive
                    # parsing instead.
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": system},
                            {"role": "user", "content": prompt},
                        ],
                        temperature=0.1,
                    )
                content = response.choices[0].message.content
                if not content:
                    raise ValueError("LLM returned an empty response")
                return content
            except (APIConnectionError, APITimeoutError, RateLimitError,
                    APIStatusError, ValueError) as exc:
                last_error = exc
                if attempt < self.retries:
                    delay = min(2 ** attempt, 4)
                    LOGGER.warning(
                        "LLM request failed (%s); retrying in %ss",
                        exc, delay,
                    )
                    time.sleep(delay)
        raise RuntimeError(f"LLM request failed after retries: {last_error}")

    # -- public API ---------------------------------------------------------

    def correct_single(
        self, filename: str, existing: dict[str, str]
    ) -> dict[str, str]:
        """Ask the model for corrected values for one file."""
        prompt = PROMPT_TEMPLATE.format(
            filename=filename,
            metadata_json=json.dumps(existing, ensure_ascii=False, indent=2),
        )
        content = self._chat(prompt, json_object=True)
        return _validate_tags(_extract_json(content), existing)

    def correct_batch(
        self, queries: list[TagQuery]
    ) -> dict[int, dict[str, str]]:
        """Correct a batch in one request.

        Returns {position_in_queries: corrected_tags}. Files the model failed
        to answer (missing/duplicate ids, unparseable response) are retried
        individually; files that still fail are simply absent from the result.
        """
        if not queries:
            return {}
        prompt = self._build_batch_prompt(queries)

        # Proactive split when the estimated prompt exceeds the token budget.
        if (len(queries) > 1 and self.max_batch_tokens is not None
                and self._estimate_tokens(prompt) > self.max_batch_tokens):
            self.batches_split += 1
            LOGGER.warning(
                "Batch of %d file(s) estimated at ~%d tokens (> limit %d); "
                "splitting into smaller batches.",
                len(queries), self._estimate_tokens(prompt),
                self.max_batch_tokens,
            )
            return self._split_and_retry(queries)

        try:
            content = self._chat(prompt, json_object=False)
        except RuntimeError as exc:
            # Reactive split: the server rejected the prompt as too long.
            if len(queries) > 1 and _is_context_error(exc):
                self.batches_split += 1
                LOGGER.warning(
                    "Batch of %d file(s) exceeded the model's context window; "
                    "splitting into smaller batches and retrying.",
                    len(queries),
                )
                return self._split_and_retry(queries)
            raise

        try:
            parsed = _extract_json_array(content)
        except (ValueError, json.JSONDecodeError) as exc:
            LOGGER.warning(
                "Batch response was not a parseable JSON array (%s); "
                "falling back to per-file queries for all %d file(s).",
                exc, len(queries),
            )
            parsed = None

        results: dict[int, dict[str, str]] = {}
        if parsed is None:
            fallback = list(range(len(queries)))
        else:
            fallback = self._match_batch_response(parsed, queries, results)

        for idx in fallback:
            q = queries[idx]
            try:
                results[idx] = self.correct_single(q.path.name, q.tags)
            except (OSError, ValueError, RuntimeError) as exc:
                LOGGER.error(
                    "Per-file fallback failed for %s: %s", q.path, exc
                )
        return results

    def _split_and_retry(
        self, queries: list[TagQuery]
    ) -> dict[int, dict[str, str]]:
        """Split a too-large batch in half and merge the results."""
        mid = len(queries) // 2
        merged: dict[int, dict[str, str]] = {}
        merged.update(self.correct_batch(queries[:mid]))
        right = self.correct_batch(queries[mid:])
        merged.update({i + mid: tags for i, tags in right.items()})
        return merged

    def _match_batch_response(
        self,
        parsed: list[Any],
        queries: list[TagQuery],
        results: dict[int, dict[str, str]],
    ) -> list[int]:
        """Match array items to expected ids; return indices needing fallback."""
        expected = {str(i): i for i in range(len(queries))}
        by_id: dict[str, Any] = {}
        ambiguous: set[str] = set()
        for item in parsed:
            if not isinstance(item, dict):
                continue
            rid = item.get("id")
            if rid is None:
                LOGGER.warning(
                    "Batch item without an 'id' field ignored: %r", item
                )
                continue
            rid = str(rid)
            if rid in by_id:
                ambiguous.add(rid)
            else:
                by_id[rid] = item

        fallback: list[int] = []
        for rid, idx in expected.items():
            if rid in ambiguous:
                LOGGER.warning(
                    "Duplicate id %r in batch response; re-querying file %s "
                    "individually.", rid, queries[idx].path.name,
                )
                fallback.append(idx)
                continue
            item = by_id.get(rid)
            if item is None:
                LOGGER.warning(
                    "Batch response missing id %r; re-querying file %s "
                    "individually.", rid, queries[idx].path.name,
                )
                fallback.append(idx)
                continue
            results[idx] = _validate_tags(item, queries[idx].tags)

        unexpected = [rid for rid in by_id if rid not in expected]
        if unexpected:
            LOGGER.warning(
                "Batch response contained %d unexpected id(s) (e.g. %s); "
                "ignored.", len(unexpected), ", ".join(unexpected[:5]),
            )
        return fallback


def write_tags(path: Path, tags: dict[str, str]) -> None:
    """Write supported values while retaining unrelated tags and audio data."""
    audio = MutagenFile(path, easy=True)
    if audio is None:
        raise ValueError("Mutagen could not reopen this audio file")
    if audio.tags is None:
        try:
            audio.add_tags()
        except Exception as exc:
            raise ValueError(
                f"Cannot create tags for this format: {exc}") from exc

    assert audio.tags is not None
    for field, key in EASY_KEY_MAP.items():
        value = tags.get(field, "").strip()
        if value:
            audio.tags[key] = [value]
        # Empty values are intentionally not written: preserve existing metadata.
    audio.save()


def write_backup(path: Path, original: dict[str, str]) -> Path:
    """Write a JSON sidecar containing the original normalized tag values."""
    backup_path = path.with_name(path.name + ".tags-backup.json")
    if backup_path.exists():
        raise FileExistsError(f"Backup already exists: {backup_path}")
    payload = {
        "source_file": path.name,
        "original_tags": original,
    }
    backup_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return backup_path


def build_parser() -> argparse.ArgumentParser:
    load_dotenv()
    """Build the command-line interface."""
    parser = argparse.ArgumentParser(
        prog="music-tag-corrector",
        description="Correct music metadata using a local OpenAI-compatible LLM.",
    )
    print("music-tag-corrector: Correct music metadata using a local OpenAI-compatible LLM.")
    parser.add_argument("--directory", type=Path, default="Music",
                        help="Directory to scan recursively")
    parser.add_argument(
        "--base-url",
        default=os.getenv("NVIDIA_BASE_URL", "http://localhost:1234/v1"),
        help="OpenAI-compatible endpoint (env: NVIDIA_BASE_URL)",
    )
    print("Using NVIDIA_BASE_URL:", os.getenv(
        "NVIDIA_BASE_URL", "http://localhost:1234/v1"))
    parser.add_argument(
        "--api-key",
        default=os.getenv("NVIDIA_API_TOKEN", ""),
        help="API key (env: NVIDIA_API_TOKEN); optional for many local servers",
    )
    print("Using NVIDIA_API_TOKEN:", os.getenv("NVIDIA_API_TOKEN", ""))
    parser.add_argument(
        "--model",
        default="qwen/qwen4-35b-a3b",
        help="Model identifier served by the endpoint (env: LLM_MODEL)",
    )
    parser.add_argument("--timeout", type=float, default=45.0,
                        help="Request timeout in seconds")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show changes without writing tags")
    parser.add_argument("--backup", action="store_true",
                        help="Save original tags to JSON sidecars")
    parser.add_argument("--yes", action="store_true",
                        help="Skip confirmation before writing")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable debug logging")
    parser.add_argument("--batch-size", type=int, default=10, metavar="N",
                        help="Number of files per LLM request (default: 10)")
    parser.add_argument(
        "--max-batch-tokens", type=int, default=None, metavar="N",
        help="Split batches whose estimated prompt size (~4 chars/token) "
             "exceeds N tokens; also split reactively on context-limit errors",
    )
    parser.add_argument(
        "--cache-path", type=Path, default=DEFAULT_CACHE_PATH, metavar="PATH",
        help="Persistent deduplication cache file "
             "(default: ~/.music-tagger-cache.json)",
    )
    parser.add_argument(
        "--no-cache", action="store_true",
        help="Ignore cached results when reading (new results are still "
             "written to the cache; combine with --no-cache-write to "
             "disable both)",
    )
    parser.add_argument(
        "--no-cache-write", action="store_true",
        help="Do not write new results to the cache (reads still apply)",
    )
    parser.add_argument(
        "--clear-cache", action="store_true",
        help="Delete the cache file before running",
    )
    parser.add_argument(
        "--prompt-version", default=PROMPT_VERSION, metavar="STR",
        help="Version tag for the prompt template; changing it invalidates "
             "cache entries (default: %(default)s)",
    )
    return parser


def _display_changes(result: FileResult) -> None:
    """Log the proposed old-to-new values for one file."""
    for field, (old, new) in result.changes.items():
        LOGGER.info("  %s: %r -> %r", field, old, new)


def run(args: argparse.Namespace) -> int:
    """Run the scan, correction, review, and write workflow."""
    configure_logging(args.verbose)
    directory: Path = args.directory.expanduser()

    if not directory.exists():
        LOGGER.error("Input path does not exist: %s", directory)
        return 2
    if not directory.is_dir():
        LOGGER.error("Input path is not a directory: %s", directory)
        return 2
    if args.batch_size < 1:
        LOGGER.error("--batch-size must be at least 1")
        return 2
    if args.max_batch_tokens is not None and args.max_batch_tokens < 1:
        LOGGER.error("--max-batch-tokens must be at least 1")
        return 2

    cache_path: Path = args.cache_path.expanduser()
    if args.clear_cache:
        if Cache.clear(cache_path):
            LOGGER.info("Cleared cache file: %s", cache_path)
        else:
            LOGGER.info("No cache file to clear at %s", cache_path)

    try:
        files = scan_music_files(directory)
    except OSError as exc:
        LOGGER.error("Could not scan directory %s: %s", directory, exc)
        return 2

    if not files:
        LOGGER.warning("No supported music files found in %s", directory)
        return 0

    LOGGER.info("Found %d supported music file(s).", len(files))

    cache = Cache(
        cache_path,
        read_enabled=not args.no_cache,
        write_enabled=not args.no_cache_write,
        model=args.model,
        prompt_version=args.prompt_version,
    )
    llm = BatchLLMClient(
        args.base_url, args.api_key, args.model, args.timeout,
        max_batch_tokens=args.max_batch_tokens,
        prompt_version=args.prompt_version,
    )
    stats = RunStats()

    # Phase 1: read tags for every file.
    read_errors: list[FileResult] = []
    queries: list[TagQuery] = []
    for index, path in enumerate(files, start=1):
        try:
            _, old_tags = read_tags(path)
        except (OSError, ValueError, Exception) as exc:
            LOGGER.error("[%d/%d] %s -> skipped: %s",
                         index, len(files), path, exc)
            read_errors.append(FileResult(path, "error", message=str(exc)))
            continue
        queries.append(TagQuery(
            path=path, index=index, tags=old_tags,
            cache_key=make_cache_key(path.name, old_tags),
        ))

    # Phase 2: resolve persistent cache hits and build the deduplicated
    # work list (one representative query per distinct cache key).
    resolved: dict[str, dict[str, str]] = {}
    pending: list[TagQuery] = []
    seen_keys: set[str] = set()
    for q in queries:
        if q.cache_key in seen_keys:
            continue
        seen_keys.add(q.cache_key)
        cached = cache.get(q.cache_key)
        if cached is not None:
            resolved[q.cache_key] = cached
        else:
            pending.append(q)

    if pending:
        LOGGER.info(
            "%d unique file(s) to query via LLM; %d already in cache.",
            len(pending), len(resolved),
        )
    else:
        LOGGER.info("All files resolved from cache; no LLM queries needed.")

    # Phase 3: query the LLM in batches; failures fall back to per-file.
    key_results: dict[str, dict[str, str]] = {}
    for start in range(0, len(pending), args.batch_size):
        batch = pending[start:start + args.batch_size]
        LOGGER.info("Querying batch of %d file(s) (%d-%d of %d pending).",
                    len(batch), start + 1, start + len(batch), len(pending))
        try:
            batch_results = llm.correct_batch(batch)
        except (OSError, ValueError, RuntimeError) as exc:
            LOGGER.warning(
                "Batch request failed (%s); retrying its files individually.",
                exc,
            )
            batch_results = {}
            for idx, q in enumerate(batch):
                try:
                    batch_results[idx] = llm.correct_single(q.path.name, q.tags)
                except (OSError, ValueError, RuntimeError) as per_file_exc:
                    LOGGER.error("  %s failed: %s", q.path, per_file_exc)
        for idx, q in enumerate(batch):
            tags = batch_results.get(idx)
            if tags is not None:
                key_results[q.cache_key] = tags

    # Phase 4: map results back onto every file, tracking provenance.
    for key, tags in key_results.items():
        cache.put(key, tags)

    stats.llm_requests = llm.requests_made
    stats.batches_split = llm.batches_split

    results: list[FileResult] = list(read_errors)
    group_seen: set[str] = set()
    for q in queries:
        key = q.cache_key
        if key in resolved:
            origin, new_tags = "persistent-cache", resolved[key]
        elif key in key_results:
            origin, new_tags = "llm", key_results[key]
        else:
            origin, new_tags = "error", None

        if key in group_seen:
            # This file shares its cache key with an earlier file: its
            # metadata was deduplicated, not queried separately.
            source = "in-run-duplicate"
            stats.cache_hits_in_run += 1
        else:
            group_seen.add(key)
            source = origin
            if origin == "persistent-cache":
                stats.cache_hits_persistent += 1

        if new_tags is None:
            LOGGER.error("[%d/%d] %s -> LLM correction failed",
                         q.index, len(files), q.path)
            results.append(FileResult(
                q.path, "error", q.tags, None,
                message="LLM correction failed for this file",
            ))
            continue

        LOGGER.info("[%d/%d] %s (metadata source: %s)",
                    q.index, len(files), q.path, source)
        result = FileResult(q.path, "ready", q.tags, new_tags, source=source)
        if result.changes:
            _display_changes(result)
        else:
            LOGGER.info("  No changes proposed.")
            result.status = "unchanged"
        results.append(result)

    # Persist cache results now (also during dry runs: only tags are gated).
    if args.dry_run:
        LOGGER.info(
            "Dry run: audio files were not modified. Cache %s.",
            "reads and writes were disabled"
            if (args.no_cache and args.no_cache_write)
            else "reads and writes still applied",
        )
    cache.save()
    if cache.added and not args.no_cache_write:
        stats.cache_entries_written = cache.added

    ready = [result for result in results if result.status == "ready"]
    if args.dry_run:
        LOGGER.info("Dry run: no files were modified.")
    elif ready:
        if not args.yes:
            answer = input(
                f"\nApply proposed metadata changes to {len(ready)} file(s)? [y/N]: "
            ).strip().lower()
            if answer not in {"y", "yes"}:
                LOGGER.info(
                    "Write operation cancelled; no files were modified.")
                _print_summary(results, changed=0, stats=stats)
                return 0

        changed = 0
        for result in ready:
            assert result.new_tags is not None and result.old_tags is not None
            try:
                if args.backup:
                    backup = write_backup(result.path, result.old_tags)
                    LOGGER.info("  Backup: %s", backup)
                write_tags(result.path, result.new_tags)
                result.status = "changed"
                changed += 1
            except (OSError, ValueError, Exception) as exc:
                result.status = "error"
                result.message = str(exc)
                LOGGER.error("Failed to write %s: %s", result.path, exc)
        _print_summary(results, changed=changed, stats=stats)
        return 1 if any(r.status == "error" for r in results) else 0

    _print_summary(results, changed=0, stats=stats)
    return 1 if any(r.status == "error" for r in results) else 0


def _print_summary(results: Iterable[FileResult], changed: int,
                   stats: RunStats | None = None) -> None:
    """Print final processing counts."""
    items = list(results)
    processed = len(items)
    errors = sum(item.status == "error" for item in items)
    skipped = sum(item.status == "unchanged" for item in items)
    proposed = sum(bool(item.changes) for item in items)
    LOGGER.info(
        "Summary: processed=%d, changed=%d, proposed=%d, skipped=%d, errors=%d",
        processed, changed, proposed, skipped, errors,
    )
    if stats is not None:
        LOGGER.info(
            "Stats: llm_requests=%d, cache_hits_persistent=%d, "
            "dedup_skipped_in_run=%d, batches_split=%d, "
            "cache_entries_written=%d",
            stats.llm_requests, stats.cache_hits_persistent,
            stats.cache_hits_in_run, stats.batches_split,
            stats.cache_entries_written,
        )


def main() -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()
    try:
        exit_code = run(args)
    except KeyboardInterrupt:
        LOGGER.error("Interrupted by user.")
        exit_code = 130
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
