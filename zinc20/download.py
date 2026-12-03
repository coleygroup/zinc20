"""
download.py — Download ZINC20 .smi or .sdf.gz files from files.docking.org.

Designed for SLURM array usage: up to N array tasks each process a chunk of
tranches.  Within each task, files are downloaded either:

  - curl mode (default): one at a time with automatic retry rounds and
    exponential backoff.  The server's TLS stack (Apache/OpenSSL 1.1.1k) drops
    connections stochastically under concurrent load, so sequential + backoff is
    essential for reliability with curl.

  - aria2 mode (--aria2): all files in the chunk are downloaded in parallel
    using aria2c with 8 connections per server (-x 8), matching the approach
    described at https://sharifsuliman.medium.com/downloading-the-zinc-database-rapidly-with-aria2-6be150db6617.
    aria2c handles retries internally; requires aria2c in PATH.

Input: A file of tranche codes (one per line) OR URLs. For smi/sdf, format is
auto-detected: lines containing '://' are treated as URLs (the tranche code is
extracted from the path); other lines are 6-char tranche codes (e.g. BEEDRO).
For sdf_urls, each line must be a full URL to a .sdf.gz shard (one URL per
line); reactivity is applied from the tranche encoded in the URL (same as sdf).

URL pattern:
    https://files.docking.org/3D/{XX}/{YYYY}/{XXYYYY}.smi
    https://files.docking.org/3D/{XX}/{YYYY}/{XXYYYY}.xaa.sdf.gz

Usage (SLURM array task — #SBATCH --array=0-99 in the shell script):
    python ./zinc20/download.py \\
        --input      tranches.txt \\
        --output-dir /scratch/zinc20_smi \\
        --mode       smi \\
        --task-id    $SLURM_ARRAY_TASK_ID \\
        --num-tasks  100 \\
        --reactivity ABC

With aria2 (faster parallel downloads):
    python ./zinc20/download.py \\
        --input      tranches.txt \\
        --output-dir /scratch/zinc20_sdf \\
        --mode       sdf \\
        --aria2 \\
        --task-id    $SLURM_ARRAY_TASK_ID \\
        --num-tasks  100 \\
        --reactivity ABC

Local usage (process all tranches as one chunk):
    python ./zinc20/download.py \\
        --input      tranches.txt \\
        --output-dir /scratch/zinc20_smi \\
        --mode       smi \\
        --task-id    0 \\
        --num-tasks  1 \\
        --reactivity ABC

Resume-safe: existing files with non-zero size are skipped automatically.

Partial-download detection (curl mode):
    A <dest>.curl marker file is created before each curl download and deleted
    only when the download completes successfully.  If the SLURM job is killed
    mid-transfer (TIME LIMIT, preemption) or curl exit-18 exhausts all inner
    retries, the .curl marker survives alongside the partial .sdf.gz on disk.
    On the next run, build_download_list detects the .curl marker and re-queues
    the file for download rather than skipping it as though it were complete.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from html.parser import HTMLParser

from zinc20.chunking import get_chunk
from zinc20.reactivity import (
    add_reactivity_arg,
    filter_tranches,
    parse_reactivity,
    tranche_reactivity,
)
from zinc20.mw_logp import (
    add_mw_logp_args,
    parse_excluded,
    filter_tranches_mw_logp,
    tranche_excluded,
)

BASE_URL = "https://files.docking.org/3D"

DOWNLOAD_DELAY = 3           # seconds between consecutive downloads
MAX_RETRY_ROUNDS = 8         # retry rounds for transient failures
INITIAL_BACKOFF = 30         # seconds to wait before first retry round
CURL_CONNECT_TIMEOUT = 30    # max seconds to establish the connection
CURL_MAX_TIME = 10000        # max seconds for the entire transfer (large files need headroom)
ARIA2_MAX_CONNECTIONS = 8    # -x/-s: connections per file
ARIA2_MAX_CONCURRENT = 1     # -j: max simultaneous file downloads; server 503s under concurrent load
ARIA2_MAX_TRIES = 10         # --max-tries: per-file retry attempts before giving up
ARIA2_RETRY_WAIT = 10        # --retry-wait: seconds between per-file retries


class _LinkParser(HTMLParser):
    """Minimal HTML parser to extract href links from a directory listing."""

    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            for attr, val in attrs:
                if attr == 'href' and val:
                    self.links.append(val)


def tranche_to_parts(tranche: str) -> tuple[str, str]:
    """'BEEDRO' -> ('BE', 'EDRO')"""
    return tranche[:2], tranche[2:]


def tranche_from_url(url: str) -> str:
    """Extract 6-char tranche code from a files.docking.org URL."""
    basename = url.rstrip('/').split('/')[-1]
    m = re.match(r'^([A-Z]{6})', basename)
    if m:
        return m.group(1)
    parts = url.split('/')
    for i, p in enumerate(parts):
        if p == '3D' and i + 2 < len(parts):
            xx, yyyy = parts[i + 1], parts[i + 2]
            if re.match(r'^[A-Z]{2}$', xx) and re.match(r'^[A-Z]{4}$', yyyy):
                return xx + yyyy
    raise ValueError(f"Cannot extract tranche code from URL: {url}")


def read_tranches(path: str) -> list[str]:
    """Read input file; return list of tranche codes (normalizing URLs → codes)."""
    tranches = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if '://' in line:
                tranches.append(tranche_from_url(line))
            else:
                tranches.append(line.upper())
    return tranches


def read_sdf_url_list(path: str) -> list[str]:
    """Read one direct .sdf.gz URL per line (for --mode sdf_urls)."""
    urls: list[str] = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if '://' not in line:
                print(
                    f"[WARN] Skipping line without URL (sdf_urls expects full URLs): "
                    f"{line[:120]!r}",
                    file=sys.stderr,
                )
                continue
            urls.append(line)
    return urls


def filter_sdf_urls_by_reactivity(urls: list[str], allowed: set) -> list[str]:
    """Keep URLs whose tranche (from path/filename) passes the reactivity filter."""
    out: list[str] = []
    for url in urls:
        try:
            code = tranche_from_url(url)
        except ValueError as e:
            print(f"[WARN] {e}", file=sys.stderr)
            continue
        if tranche_reactivity(code) in allowed:
            out.append(url)
    return out


def filter_sdf_urls_by_mw_logp(
    urls: list[str], excluded_mw: frozenset, excluded_logp: frozenset
) -> list[str]:
    """Keep URLs whose tranche (from path/filename) is not excluded by MW or clogP bins."""
    if not excluded_mw and not excluded_logp:
        return urls
    out: list[str] = []
    for url in urls:
        try:
            code = tranche_from_url(url)
        except ValueError as e:
            print(f"[WARN] {e}", file=sys.stderr)
            continue
        if not tranche_excluded(code, excluded_mw, excluded_logp):
            out.append(url)
    return out


def discover_sdf_shards(tranche: str) -> list[str]:
    """List the tranche directory via curl; return sorted URLs for all .sdf.gz shards."""
    xx, yyyy = tranche_to_parts(tranche)
    dir_url = f"{BASE_URL}/{xx}/{yyyy}/"

    try:
        result = subprocess.run(
            # -L: follow http→https redirects; without it curl returns the 301 HTML
            # body, so the parser sees no .sdf.gz links.
            ['curl', '-sL', '--insecure', dir_url],
            capture_output=True, text=True, timeout=1000,
        )
        if result.returncode != 0:
            print(f"[WARN] Could not list directory {dir_url}: curl exit {result.returncode}",
                  file=sys.stderr)
            return []
        html = result.stdout
    except subprocess.TimeoutExpired:
        print(f"[WARN] Timeout listing directory {dir_url}", file=sys.stderr)
        return []
    except FileNotFoundError:
        print("[ERROR] curl not found. Please ensure curl is in your PATH.", file=sys.stderr)
        sys.exit(1)

    parser = _LinkParser()
    parser.feed(html)

    shard_re = re.compile(rf'^{re.escape(tranche)}\.x[a-z]+\.sdf\.gz$')
    shards = []
    for link in parser.links:
        name = link.rstrip('/').split('/')[-1]
        if shard_re.match(name):
            shards.append(f"{BASE_URL}/{xx}/{yyyy}/{name}")

    return sorted(shards)


def strip_smi_header(path: str) -> None:
    """Remove the 'smiles zinc_id' header line from a .smi file if present."""
    with open(path, 'r') as fh:
        first = fh.readline()
        if first.strip().lower() == 'smiles zinc_id':
            rest = fh.read()
            with open(path, 'w') as out:
                out.write(rest)


def _has_smi_header(path: str) -> bool:
    """Return True if the .smi file still has the 'smiles zinc_id' header.

    Successfully downloaded .smi files have this header stripped by
    strip_smi_header(); its presence indicates a partial/incomplete download.
    """
    try:
        with open(path, 'r') as fh:
            first = fh.readline()
            return first.strip().lower() == 'smiles zinc_id'
    except OSError:
        return False


def build_download_list(
    tranches: list[str],
    output_dir: str,
    mode: str,
) -> list[tuple[str, str]]:
    """
    Return a list of (url, dest_path) pairs for all files to download.

    Skip logic (in order):
      1. dest + ".404" exists  → permanently missing; skip always.
      2. dest exists, non-zero size, no ".aria2", no ".curl", AND (for .smi)
         the header has been stripped → fully downloaded; skip.
      3. dest exists with dest + ".aria2" → partial aria2c download interrupted
                               mid-flight; include so aria2c can resume it
                               (--continue=true) or curl can overwrite it.
      4. dest exists with dest + ".curl" → partial curl download (SLURM killed
                               mid-transfer or exit-18 exhausted retries);
                               include so curl can resume with -C -.
      5. (smi only) dest exists, non-zero size, header still present
                               → partial curl download; include so curl can
                               resume with -C -.

    For 'sdf' mode, fetches directory listings to discover shards.
    """
    pairs: list[tuple[str, str]] = []

    for tranche in tranches:
        xx, yyyy = tranche_to_parts(tranche)
        tranche_dir = os.path.join(output_dir, xx, yyyy)

        if mode == 'smi':
            url = f"{BASE_URL}/{xx}/{yyyy}/{tranche}.smi"
            dest = os.path.join(tranche_dir, f"{tranche}.smi")
            if os.path.exists(dest + ".404"):
                print(f"[SKIP-404] {os.path.basename(dest)}", file=sys.stderr)
            elif (os.path.exists(dest) and os.path.getsize(dest) > 0
                    and not os.path.exists(dest + '.aria2')
                    and not _has_smi_header(dest)):
                print(f"[SKIP] {dest}", file=sys.stderr)
            else:
                if os.path.exists(dest + '.aria2'):
                    print(f"[RESUME] {os.path.basename(dest)} (interrupted aria2c download)",
                          file=sys.stderr)
                elif os.path.exists(dest) and os.path.getsize(dest) > 0:
                    print(f"[RESUME] {os.path.basename(dest)} (partial download, "
                          f"{os.path.getsize(dest)} bytes on disk)",
                          file=sys.stderr)
                pairs.append((url, dest))

        else:  # sdf
            shards = discover_sdf_shards(tranche)
            if not shards:
                print(f"[WARN] No .sdf.gz shards found for tranche {tranche}", file=sys.stderr)
                continue
            print(f"[INFO] Tranche {tranche}: {len(shards)} shard(s)", file=sys.stderr)
            for shard_url in shards:
                fname = shard_url.split('/')[-1]
                dest = os.path.join(tranche_dir, fname)
                if os.path.exists(dest + ".404"):
                    print(f"[SKIP-404] {fname}", file=sys.stderr)
                elif (os.path.exists(dest) and os.path.getsize(dest) > 0
                        and not os.path.exists(dest + '.aria2')
                        and not os.path.exists(dest + '.curl')):
                    print(f"[SKIP] {dest}", file=sys.stderr)
                else:
                    if os.path.exists(dest + '.aria2'):
                        print(f"[RESUME] {fname} (interrupted aria2c download)",
                              file=sys.stderr)
                    elif os.path.exists(dest + '.curl'):
                        part = os.path.getsize(dest) if os.path.exists(dest) else 0
                        print(f"[RESUME] {fname} (interrupted curl download, "
                              f"{part} bytes on disk)",
                              file=sys.stderr)
                    pairs.append((shard_url, dest))

    return pairs


def build_download_list_sdf_urls(
    urls: list[str],
    output_dir: str,
) -> list[tuple[str, str]]:
    """Build (url, dest) pairs from explicit shard URLs; same layout/skip rules as discovered SDF."""
    pairs: list[tuple[str, str]] = []
    for url in urls:
        try:
            tranche = tranche_from_url(url)
        except ValueError as e:
            print(f"[WARN] {e}", file=sys.stderr)
            continue
        xx, yyyy = tranche_to_parts(tranche)
        tranche_dir = os.path.join(output_dir, xx, yyyy)
        fname = url.rstrip('/').split('/')[-1]
        dest = os.path.join(tranche_dir, fname)
        if os.path.exists(dest + ".404"):
            print(f"[SKIP-404] {fname}", file=sys.stderr)
        elif (os.path.exists(dest) and os.path.getsize(dest) > 0
                and not os.path.exists(dest + '.aria2')
                and not os.path.exists(dest + '.curl')):
            print(f"[SKIP] {dest}", file=sys.stderr)
        else:
            if os.path.exists(dest + '.aria2'):
                print(f"[RESUME] {fname} (interrupted aria2c download)",
                      file=sys.stderr)
            elif os.path.exists(dest + '.curl'):
                part = os.path.getsize(dest) if os.path.exists(dest) else 0
                print(f"[RESUME] {fname} (interrupted curl download, "
                      f"{part} bytes on disk)",
                      file=sys.stderr)
            pairs.append((url, dest))
    return pairs


def _is_html_redirect(path: str) -> bool:
    """Return True if the file contains an HTML 301 Moved Permanently body.

    This happens when the server sends a redirect as an HTML page body rather
    than a proper HTTP Location header, causing curl to write the HTML to disk
    instead of following the redirect.
    """
    try:
        with open(path, 'r', errors='replace') as fh:
            head = fh.read(1024)
        return '301 Moved Permanently' in head
    except OSError:
        return False


def _run_curl(url: str, dest: str, resume: bool = False) -> str:
    """Run a single curl attempt; returns 'ok', 'not_found', 'partial', or 'error'.

    'partial' (exit 18) means the server closed the connection mid-transfer.
    The partial file is left on disk so the caller can resume with -C -.
    """
    cmd = [
        'curl', '-sSL',
        '--insecure',
        '--fail',
        '--connect-timeout', str(CURL_CONNECT_TIMEOUT),
        '--max-time', str(CURL_MAX_TIME),
    ]
    if resume:
        cmd += ['-C', '-']
    cmd += ['-o', dest, url]

    fname = os.path.basename(dest)
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=CURL_MAX_TIME + 60,
        )
        if result.returncode == 0:
            if os.path.exists(dest) and os.path.getsize(dest) > 0:
                # Remove any leftover control files so the skip logic in
                # build_download_list doesn't flag this as incomplete.
                aria2_ctrl = dest + '.aria2'
                if os.path.exists(aria2_ctrl):
                    os.unlink(aria2_ctrl)
                curl_marker = dest + '.curl'
                if os.path.exists(curl_marker):
                    os.unlink(curl_marker)
                return "ok"
            # curl exited 0 but the file is missing or empty — log it clearly.
            size = os.path.getsize(dest) if os.path.exists(dest) else -1
            print(f"    [ERR-DETAIL] {fname}: curl exit 0 but file size={size}",
                  file=sys.stderr)
            if os.path.exists(dest):
                os.unlink(dest)
            return "error"

        # curl --fail exits 22 on HTTP errors; check stderr for 404/416
        stderr_lower = result.stderr.lower()
        if result.returncode == 22 and '404' in stderr_lower:
            if os.path.exists(dest):
                os.unlink(dest)
            return "not_found"

        # 416 Range Not Satisfiable: the resume offset equals the full file
        # size, meaning the file is already complete.  Treat as success.
        if result.returncode == 22 and '416' in stderr_lower:
            if os.path.exists(dest) and os.path.getsize(dest) > 0:
                aria2_ctrl = dest + '.aria2'
                if os.path.exists(aria2_ctrl):
                    os.unlink(aria2_ctrl)
                curl_marker = dest + '.curl'
                if os.path.exists(curl_marker):
                    os.unlink(curl_marker)
                return "ok"

        # Exit 18: server closed the connection before the transfer finished.
        # Keep the partial file on disk so the caller can resume with -C -.
        if result.returncode == 18:
            partial_size = os.path.getsize(dest) if os.path.exists(dest) else 0
            stderr_snippet = result.stderr.strip().replace('\n', ' | ')
            print(f"    [ERR-DETAIL] {fname}: curl exit 18 (partial transfer, "
                  f"{partial_size} bytes on disk): {stderr_snippet}",
                  file=sys.stderr)
            return "partial"

        # Log the actual curl error so we can diagnose failures.
        stderr_snippet = result.stderr.strip().replace('\n', ' | ')
        print(f"    [ERR-DETAIL] {fname}: curl exit {result.returncode}: {stderr_snippet}",
              file=sys.stderr)
        if os.path.exists(dest):
            os.unlink(dest)
        return "error"
    except subprocess.TimeoutExpired:
        print(f"    [ERR-DETAIL] {fname}: subprocess timeout after {CURL_MAX_TIME + 60}s",
              file=sys.stderr)
        if os.path.exists(dest):
            os.unlink(dest)
        return "error"
    except FileNotFoundError:
        print("[ERROR] curl not found in PATH.", file=sys.stderr)
        sys.exit(1)


def _curl_download(url: str, dest: str) -> str:
    """
    Download a single file via curl.  Returns "ok", "not_found" (HTTP 404,
    permanent — never retry), or "error" (transient — retry later).

    Exit-18 handling (server closed connection mid-transfer):
        If a non-empty partial file already exists (from a previous call or a
        previous outer retry round), the download starts with -C - immediately.
        On exit 18, the partial file is kept and we retry with -C - up to 2
        more times.  If all resume attempts fail, the partial file is left on
        disk so the outer retry-round loop can resume it rather than restarting
        from byte 0.

    If the server returns an HTML 301 redirect page as the file body (instead
    of a proper HTTP redirect header), the download is retried once using
    https in place of http.
    """
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)

    # Write .curl marker before starting; only removed on a successful
    # completion.  If the job is killed or exit 18 leaves a partial file, the
    # marker survives and tells build_download_list to treat the file as
    # incomplete rather than skipping it as fully downloaded.
    curl_marker = dest + '.curl'
    open(curl_marker, 'w').close()

    # If a partial file already exists (e.g. from a previous outer retry round
    # that hit exit 18), start with -C - straight away.
    has_partial = os.path.exists(dest) and os.path.getsize(dest) > 0
    status = _run_curl(url, dest, resume=has_partial)

    # Resume partial downloads (exit 18) up to 2 more times before giving up.
    resume_attempts = 0
    while status == "partial" and resume_attempts < 2:
        resume_attempts += 1
        print(f"    [RESUME] Resuming partial download (attempt {resume_attempts}/2) "
              f"with -C - ...", file=sys.stderr)
        time.sleep(DOWNLOAD_DELAY)
        status = _run_curl(url, dest, resume=True)

    if status == "partial":
        # Still failing after resume attempts — leave the partial file on disk
        # so the outer retry-round loop can resume it rather than restart.
        fname = os.path.basename(dest)
        partial_size = os.path.getsize(dest) if os.path.exists(dest) else 0
        print(f"    [ERR-DETAIL] {fname}: giving up on this round with {partial_size} bytes "
              f"on disk; outer retry will resume", file=sys.stderr)
        status = "error"

    if status == "ok" and _is_html_redirect(dest):
        os.unlink(dest)
        if url.startswith('http://'):
            https_url = 'https://' + url[len('http://'):]
            print("  [REDIRECT] HTML 301 in downloaded file — retrying with https",
                  file=sys.stderr)
            status = _run_curl(https_url, dest)
        else:
            status = "error"

    if status == "ok":
        if os.path.exists(curl_marker):
            os.unlink(curl_marker)
    elif status == "not_found":
        # .404 marker takes over; clean up .curl so it doesn't linger.
        if os.path.exists(curl_marker):
            os.unlink(curl_marker)
    elif status == "error":
        # After exit 18, a resume attempt can fail with e.g. exit 52 (empty reply);
        # _run_curl removes dest in that case but does not touch .curl.  Drop the
        # marker when there is no partial file, or build_download_list will see
        # .curl without dest and crash on getsize(dest).
        if not os.path.exists(dest) or os.path.getsize(dest) == 0:
            if os.path.exists(curl_marker):
                os.unlink(curl_marker)

    return status


def download_with_retries(pairs: list[tuple[str, str]], strip_smi: bool) -> None:
    """
    Download all (url, dest_path) pairs sequentially via curl with retry
    rounds and exponential backoff.  404s are permanent and never retried.
    """
    if not pairs:
        return

    pending = list(pairs)
    not_found: list[tuple[str, str]] = []
    succeeded: list[tuple[str, str]] = []
    backoff = INITIAL_BACKOFF

    for round_num in range(MAX_RETRY_ROUNDS + 1):
        if not pending:
            break

        label = "Initial download" if round_num == 0 else f"Retry round {round_num}"
        print(f"[INFO] {label}: {len(pending)} file(s)", file=sys.stderr)

        if round_num > 0:
            print(f"[INFO] Waiting {backoff:.0f}s before retry ...",
                  file=sys.stderr)
            time.sleep(backoff)
            backoff = min(backoff * 2, 120)

        still_failing: list[tuple[str, str]] = []
        for i, (url, dest) in enumerate(pending):
            status = _curl_download(url, dest)
            if status == "ok":
                if strip_smi and dest.endswith('.smi'):
                    strip_smi_header(dest)
                succeeded.append((url, dest))
                print(f"  [OK]  ({i+1}/{len(pending)}) "
                      f"{os.path.basename(dest)}", file=sys.stderr)
            elif status == "not_found":
                not_found.append((url, dest))
                # Write a marker so future runs skip this file immediately.
                try:
                    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
                    open(dest + ".404", 'w').close()
                except OSError:
                    pass
                print(f"  [404] ({i+1}/{len(pending)}) "
                      f"{os.path.basename(dest)}", file=sys.stderr)
            else:
                still_failing.append((url, dest))
                print(f"  [ERR] ({i+1}/{len(pending)}) "
                      f"{os.path.basename(dest)}", file=sys.stderr)

            if i < len(pending) - 1:
                time.sleep(DOWNLOAD_DELAY)

        pending = still_failing

    print(f"\n{'='*60}", file=sys.stderr)
    print("Download summary:", file=sys.stderr)
    print(f"  Succeeded:  {len(succeeded)}", file=sys.stderr)
    print(f"  Not found:  {len(not_found)}  (404 — do not exist on server)",
          file=sys.stderr)
    print(f"  Failed:     {len(pending)}  (transient errors after all retries)",
          file=sys.stderr)
    print(f"{'='*60}", file=sys.stderr)

    if not_found:
        print("\nPermanently missing (404):", file=sys.stderr)
        for url, _ in not_found:
            print(f"  {url}", file=sys.stderr)

    if pending:
        print(f"\nStill failing after {MAX_RETRY_ROUNDS} retry rounds:",
              file=sys.stderr)
        for url, _ in pending:
            print(f"  {url}", file=sys.stderr)
        sys.exit(1)


def _parse_aria2_404s(
    log_path: str,
    pairs: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """
    Parse an aria2c log file and return (url, dest) pairs that received HTTP 404.

    aria2c logs a "Download aborted" line containing the URI, followed shortly
    by an error line with "HTTP response code is 404".  For each known URL we
    search its occurrence in the log and check a surrounding window for that
    phrase.  The window-based approach is intentionally loose about exact log
    format so it works across aria2c versions.
    """
    try:
        with open(log_path) as fh:
            log_text = fh.read()
    except OSError:
        return []

    not_found = []
    for url, dest in pairs:
        pos = log_text.find(url)
        if pos == -1:
            continue
        window = log_text[max(0, pos - 200) : pos + len(url) + 400]
        if 'HTTP response code is 404' in window or 'Resource not found' in window:
            not_found.append((url, dest))

    return not_found


def download_with_aria2(pairs: list[tuple[str, str]], strip_smi: bool = False) -> None:
    """
    Download all (url, dest_path) pairs in parallel using aria2c.

    Writes a temporary aria2c input file with per-URL dir/out options so that
    each file lands at its correct destination path, then invokes:

        aria2c -i <file> -j 1 -x 5 --continue=true --auto-file-renaming=false ...

    Multiple connections per file (-x 5 -s 5): the server responds with 503 when
    multiple connections for different files (-j >1) are made at the same time
    ( too many concurrent files are opened simultaneously). 
    aria2c handles per-file retry internally via
    --max-tries/--retry-wait, and resumes partial downloads with --continue.

    Resume behaviour (SLURM preemption / time-limit):
        aria2c writes a <dest>.aria2 control file while a download is in
        progress.  If the job is killed mid-download that control file survives.
        build_download_list detects it and re-queues the file; on the next run
        aria2c resumes from the byte offset recorded in the control file rather
        than restarting from scratch.

    404 handling:
        aria2c does not write .404 marker files automatically.  After the run
        this function parses the aria2c log, identifies any URL that received
        an HTTP 404 response, and writes a persistent <dest>.404 marker for
        each — matching the curl path's behaviour so that subsequent runs skip
        those URLs instantly via build_download_list.
    """
    if not pairs:
        return

    for _, dest in pairs:
        os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)

    tmp_dir = tempfile.mkdtemp()
    url_file = os.path.join(tmp_dir, 'aria2.urls')
    log_file = os.path.join(tmp_dir, 'aria2.log')

    abs_pairs: list[tuple[str, str]] = []
    with open(url_file, 'w') as fh:
        for url, dest in pairs:
            dest = os.path.abspath(dest)
            abs_pairs.append((url, dest))
            # aria2c doesn't handle the HTTP→HTTPS redirect cleanly (503s);
            # force https:// directly so no redirect is needed.
            aria2_url = 'https://' + url[len('http://'):] if url.startswith('http://') else url
            # aria2_url = url
            fh.write(f"{aria2_url}\n")
            fh.write(f" dir={os.path.dirname(dest)}\n")
            fh.write(f" out={os.path.basename(dest)}\n")

    print(f"[INFO] aria2c: downloading {len(pairs)} file(s) "
          f"(-j {ARIA2_MAX_CONCURRENT}, -x {ARIA2_MAX_CONNECTIONS}, "
          f"--max-tries={ARIA2_MAX_TRIES}, --retry-wait={ARIA2_RETRY_WAIT}s)",
          file=sys.stderr)

    cmd = [
        'aria2c',
        '-i', url_file,
        '-j', str(ARIA2_MAX_CONCURRENT),
        '-x', str(ARIA2_MAX_CONNECTIONS),
        '-s', str(ARIA2_MAX_CONNECTIONS),
        f'--max-tries={ARIA2_MAX_TRIES}',
        f'--retry-wait={ARIA2_RETRY_WAIT}',
        f'--connect-timeout={CURL_CONNECT_TIMEOUT}',
        '--continue=true',
        '--auto-file-renaming=false',
        '--allow-overwrite=false',
        f'--log={log_file}',
        '--log-level=warn',
        '--summary-interval=60',
    ]

    try:
        result = subprocess.run(cmd)
    except FileNotFoundError:
        print("[ERROR] aria2c not found in PATH.", file=sys.stderr)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        sys.exit(1)

    # --- 404 detection and marker writing -----------------------------------
    not_found = _parse_aria2_404s(log_file, abs_pairs)
    for url, dest in not_found:
        try:
            open(dest + '.404', 'w').close()
        except OSError:
            pass

    shutil.rmtree(tmp_dir, ignore_errors=True)

    # --- summary ------------------------------------------------------------
    not_found_urls = {url for url, _ in not_found}

    def _is_complete(dest: str) -> bool:
        return (os.path.exists(dest) and os.path.getsize(dest) > 0
                and not os.path.exists(dest + '.aria2'))

    succeeded = [p for p in abs_pairs if _is_complete(p[1])]
    failed = [p for p in abs_pairs
              if p[0] not in not_found_urls and not _is_complete(p[1])]

    if strip_smi:
        for _, dest in succeeded:
            if dest.endswith('.smi'):
                strip_smi_header(dest)

    print(f"\n{'='*60}", file=sys.stderr)
    print("aria2c download summary:", file=sys.stderr)
    print(f"  Succeeded:  {len(succeeded)}", file=sys.stderr)
    print(f"  Not found:  {len(not_found)}  (404 — .404 markers written)",
          file=sys.stderr)
    print(f"  Failed:     {len(failed)}  (transient or unknown errors)",
          file=sys.stderr)
    print(f"{'='*60}", file=sys.stderr)

    if not_found:
        print("\nPermanently missing (404):", file=sys.stderr)
        for url, _ in not_found:
            print(f"  {url}", file=sys.stderr)

    if failed:
        print("\nFailed (may succeed on re-run):", file=sys.stderr)
        for url, _ in failed:
            print(f"  {url}", file=sys.stderr)

    # Exit non-zero only for genuinely unresolved failures, not pure 404s.
    if result.returncode != 0 and failed:
        print(f"\n[ERROR] aria2c exited with code {result.returncode}",
              file=sys.stderr)
        sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser(
        description="Download ZINC20 .smi or .sdf.gz files (chunk of tranches per invocation).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '--input', required=True,
        help="Input file: for smi/sdf, tranche codes or URLs (see module docstring); "
             "for sdf_urls, one direct .sdf.gz URL per line.",
    )
    parser.add_argument('--output-dir', required=True,
                        help="Root output directory. Files are placed in {output-dir}/{XX}/{YYYY}/.")
    parser.add_argument(
        '--mode', required=True, choices=['smi', 'sdf', 'sdf_urls'],
        help="'smi' downloads the .smi file; "
             "'sdf' lists each tranche directory and downloads all .sdf.gz shards; "
             "'sdf_urls' downloads only the .sdf.gz URLs listed in --input (no directory listing), "
             "after the same --reactivity filter (tranche inferred per URL).",
    )
    parser.add_argument('--task-id', type=int, required=True,
                        help="0-indexed task ID (set to $SLURM_ARRAY_TASK_ID).")
    parser.add_argument('--num-tasks', type=int, required=True,
                        help="Total number of array tasks (e.g. 100). "
                             "Determines chunk size: ceil(N / num_tasks) items per task "
                             "(tranches for smi/sdf, URLs for sdf_urls).")
    parser.add_argument('--aria2', action='store_true',
                        help="Use aria2c instead of curl for downloading. "
                             f"Runs aria2c -x {ARIA2_MAX_CONNECTIONS} for parallel connections "
                             "per server. aria2c must be in PATH.")
    add_reactivity_arg(parser)
    add_mw_logp_args(parser)
    args = parser.parse_args()

    allowed = parse_reactivity(args.reactivity)
    excluded_mw = parse_excluded(args.exclude_mw)
    excluded_logp = parse_excluded(args.exclude_logp)

    if args.mode == 'sdf_urls':
        all_urls = read_sdf_url_list(args.input)
        if not all_urls:
            print("[ERROR] No URLs found in input file.", file=sys.stderr)
            sys.exit(1)
        before = len(all_urls)
        all_urls = filter_sdf_urls_by_reactivity(all_urls, allowed)
        print(f"[INFO] Reactivity filter '{args.reactivity}': "
              f"{len(all_urls)}/{before} URLs retained.", file=sys.stderr)
        if excluded_mw or excluded_logp:
            before = len(all_urls)
            all_urls = filter_sdf_urls_by_mw_logp(all_urls, excluded_mw, excluded_logp)
            print(f"[INFO] MW/clogP filter (exclude MW={sorted(excluded_mw)}, "
                  f"clogP={sorted(excluded_logp)}): "
                  f"{len(all_urls)}/{before} URLs retained.", file=sys.stderr)
        chunk = get_chunk(all_urls, args.task_id, args.num_tasks)
        if not chunk:
            print(f"[INFO] Task {args.task_id}: empty chunk (N={len(all_urls)}, "
                  f"num_tasks={args.num_tasks}). Nothing to do.", file=sys.stderr)
            sys.exit(0)
        print(f"[INFO] Task {args.task_id}/{args.num_tasks}: "
              f"processing {len(chunk)} URL(s)", file=sys.stderr)
        pairs = build_download_list_sdf_urls(chunk, args.output_dir)
    else:
        all_tranches = read_tranches(args.input)
        if not all_tranches:
            print("[ERROR] No tranches found in input file.", file=sys.stderr)
            sys.exit(1)

        before = len(all_tranches)
        all_tranches = filter_tranches(all_tranches, allowed)
        print(f"[INFO] Reactivity filter '{args.reactivity}': "
              f"{len(all_tranches)}/{before} tranches retained.", file=sys.stderr)
        if excluded_mw or excluded_logp:
            before = len(all_tranches)
            all_tranches = filter_tranches_mw_logp(all_tranches, excluded_mw, excluded_logp)
            print(f"[INFO] MW/clogP filter (exclude MW={sorted(excluded_mw)}, "
                  f"clogP={sorted(excluded_logp)}): "
                  f"{len(all_tranches)}/{before} tranches retained.", file=sys.stderr)

        tranches = get_chunk(all_tranches, args.task_id, args.num_tasks)
        if not tranches:
            print(f"[INFO] Task {args.task_id}: empty chunk (N={len(all_tranches)}, "
                  f"num_tasks={args.num_tasks}). Nothing to do.", file=sys.stderr)
            sys.exit(0)

        print(f"[INFO] Task {args.task_id}/{args.num_tasks}: "
              f"processing {len(tranches)} tranche(s)", file=sys.stderr)

        pairs = build_download_list(tranches, args.output_dir, args.mode)

    if not pairs:
        print("[INFO] All files already downloaded. Nothing to do.", file=sys.stderr)
        sys.exit(0)

    if args.aria2:
        download_with_aria2(pairs, strip_smi=(args.mode == 'smi'))
    else:
        download_with_retries(pairs, strip_smi=(args.mode == 'smi'))


if __name__ == '__main__':
    main()
