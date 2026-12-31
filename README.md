# Ergon
A personal collection of Python scripts and tools.

## music_tag_corrector.py

Corrects music metadata using a local OpenAI-compatible LLM (e.g. LM Studio,
llama.cpp, NVIDIA NIM). It scans a directory recursively, asks the model to
fix tags using the existing metadata and filename as evidence, shows you the
proposed changes, and writes them only after confirmation.

```bash
python music_tag_corrector.py --directory Music --dry-run
python music_tag_corrector.py --directory Music --backup --yes
```

### Batch processing

Files are grouped into batches (`--batch-size N`, default 10) and each batch
is sent to the LLM in a **single request**. The model is instructed to return
a JSON array with one object per file, keyed by the `"id"` (the file's
0-based index within the batch):

```json
[
  {"id": "0", "title": "...", "artist": "...", "album": "...", "album_artist": "...", "track_number": "1", "disc_number": "1", "date": "2020", "genre": "...", "comment": ""},
  ...
]
```

The prompt explicitly requires **only valid JSON matching this schema — no
prose, no markdown fences**. The client still parses defensively:

- If the response is not a parseable JSON array, every file in the batch is
  retried individually (single-file request).
- If an `id` is missing, duplicated, or the array has unexpected/extra ids,
  a warning is logged and only the affected files are retried individually.

**Context-window handling:** batches are split in half and retried when
(a) the estimated prompt size (~4 chars/token) exceeds `--max-batch-tokens`
if set, or (b) the API rejects the request with a context/token-limit error.
Each split is counted and reported in the summary.

### Caching & deduplication

Two levels of deduplication avoid redundant LLM queries:

1. **In-run:** every file gets a cache key = SHA-256 of a normalized JSON of
   `{filename, tags}`. Files with identical keys within one run share a
   single LLM query (common with duplicate files or compilations).
2. **Persistent:** results are stored in a JSON cache file (default
   `~/.music-tagger-cache.json`) mapping `cache_key → corrected tags`. On
   later runs, cache hits skip the LLM entirely.

Each cache entry is stamped with the **model name and prompt version**
(`--prompt-version`); entries produced by a different model or prompt version
are treated as misses (they are kept on disk but ignored). The cache file is
written atomically (temp file + rename) so an interrupted run cannot corrupt
it.

Per-file logging shows the metadata source: `llm` (fresh response),
`in-run-duplicate` (shared its key with an earlier file), or
`persistent-cache`.

### CLI flags

| Flag | Default | Description |
| --- | --- | --- |
| `--directory PATH` | `Music` | Directory to scan recursively |
| `--base-url URL` | `$NVIDIA_BASE_URL` or `http://localhost:1234/v1` | OpenAI-compatible endpoint |
| `--api-key KEY` | `$NVIDIA_API_TOKEN` | API key (optional for local servers) |
| `--model NAME` | `qwen/qwen4-35b-a3b` | Model identifier |
| `--timeout SECS` | `45.0` | Request timeout |
| `--dry-run` | off | Show changes without writing tags |
| `--backup` | off | Save original tags to JSON sidecars |
| `--yes` | off | Skip confirmation before writing |
| `--verbose` | off | Debug logging |
| `--batch-size N` | `10` | Files per LLM request |
| `--max-batch-tokens N` | unset | Split batches whose estimated prompt size exceeds N tokens (heuristic: ~4 chars/token) |
| `--cache-path PATH` | `~/.music-tagger-cache.json` | Persistent cache file |
| `--no-cache` | off | Ignore cached results when reading (new results are still written; see below) |
| `--no-cache-write` | off | Do not write new results to the cache (reads still apply) |
| `--clear-cache` | off | Delete the cache file before running |
| `--prompt-version STR` | `batch-1` | Cache-busting version tag for the prompt template |

### Cache behavior notes & assumptions

- `--no-cache` disables cache **reads** only; fresh results are still written
  so future runs benefit. Use `--no-cache` + `--no-cache-write` together to
  bypass the cache completely.
- `--clear-cache` deletes the cache file and **continues** the run (with an
  empty cache), rather than exiting.
- `--dry-run` never writes audio tags, but the cache is still read and
  populated (this is logged explicitly).
- If `--max-batch-tokens` is omitted, there is no proactive size-based
  splitting; `--batch-size` governs batch size, and reactive splitting still
  happens if the server reports a context-limit error.
- Batch ids are 0-based indices within each batch request.
- The JSON schema keeps the tool's existing field names
  (`track_number`, `disc_number`, `date`) rather than `track`/`disc`/`year`,
  so single-file and batch responses share the same validation code.
- The final summary reports `llm_requests`, `cache_hits_persistent`,
  `dedup_skipped_in_run`, `batches_split`, and `cache_entries_written`.

### Dependencies

See `requirements.txt` (`mutagen`, `openai`, `python-dotenv`). No additional
dependencies were introduced for batching or caching — the cache uses only
the Python standard library (`hashlib`, `tempfile`, `json`, `os`).
