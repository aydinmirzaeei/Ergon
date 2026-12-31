from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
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

    @property
    def changes(self) -> dict[str, tuple[str, str]]:
        if self.old_tags is None or self.new_tags is None:
            return {}
        return {
            key: (self.old_tags.get(key, ""), self.new_tags.get(key, ""))
            for key in TAG_FIELDS
            if self.old_tags.get(key, "") != self.new_tags.get(key, "")
        }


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


class LLMTagCorrector:
    """OpenAI-compatible chat-completions client for a local LLM."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 45.0,
        retries: int = 1,
    ) -> None:
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key or "not-needed",
            timeout=timeout,
            max_retries=0,
        )
        self.model = model
        self.retries = retries

    def correct(self, filename: str, existing: dict[str, str]) -> dict[str, str]:
        """Ask the model for corrected values and validate the returned fields."""
        prompt = PROMPT_TEMPLATE.format(
            filename=filename,
            metadata_json=json.dumps(existing, ensure_ascii=False, indent=2),
        )
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": "Return valid JSON only. Never include markdown.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.1,
                    response_format={"type": "json_object"},
                )
                content = response.choices[0].message.content
                if not content:
                    raise ValueError("LLM returned an empty response")
                raw = _extract_json(content)
                corrected: dict[str, str] = {}
                for field in TAG_FIELDS:
                    value = raw.get(field)
                    if value is None:
                        corrected[field] = existing.get(field, "")
                    elif isinstance(value, (str, int, float)):
                        normalized = str(value).strip()
                        # Empty model output never erases an existing tag.
                        corrected[field] = normalized or existing.get(
                            field, "")
                    else:
                        LOGGER.warning(
                            "Ignoring non-scalar LLM value for field %s", field
                        )
                        corrected[field] = existing.get(field, "")
                return corrected
            except (APIConnectionError, APITimeoutError, RateLimitError, APIStatusError,
                    ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < self.retries:
                    delay = min(2 ** attempt, 4)
                    LOGGER.warning(
                        "LLM request failed (%s); retrying in %ss",
                        exc, delay,
                    )
                    time.sleep(delay)
        raise RuntimeError(f"LLM request failed after retries: {last_error}")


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

    try:
        files = scan_music_files(directory)
    except OSError as exc:
        LOGGER.error("Could not scan directory %s: %s", directory, exc)
        return 2

    if not files:
        LOGGER.warning("No supported music files found in %s", directory)
        return 0

    LOGGER.info("Found %d supported music file(s).", len(files))
    llm = LLMTagCorrector(args.base_url, args.api_key,
                          args.model, args.timeout)

    results: list[FileResult] = []
    for index, path in enumerate(files, start=1):
        LOGGER.info("[%d/%d] %s", index, len(files), path)
        try:
            _, old_tags = read_tags(path)
            new_tags = llm.correct(path.name, old_tags)
            result = FileResult(path, "ready", old_tags, new_tags)
            if result.changes:
                _display_changes(result)
            else:
                LOGGER.info("  No changes proposed.")
                result.status = "unchanged"
            results.append(result)
        except (OSError, ValueError, RuntimeError, Exception) as exc:
            LOGGER.error("  Skipped: %s", exc)
            results.append(FileResult(path, "error", message=str(exc)))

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
                _print_summary(results, changed=0)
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
        _print_summary(results, changed=changed)
        return 1 if any(r.status == "error" for r in results) else 0

    _print_summary(results, changed=0)
    return 1 if any(r.status == "error" for r in results) else 0


def _print_summary(results: Iterable[FileResult], changed: int) -> None:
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
