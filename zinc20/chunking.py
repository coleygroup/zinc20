"""
chunking.py — Shared utility for chunking SLURM array tasks.

Each array task (task_id 0..num_tasks-1) gets a contiguous slice of items.
If task_id >= len(items), returns an empty list (task exits cleanly).

Usage:
    from zinc20.chunking import get_chunk, read_lines

    items = read_lines("tranches.txt")
    chunk = get_chunk(items, task_id=int(os.environ["SLURM_ARRAY_TASK_ID"]), num_tasks=100)
    if not chunk:
        sys.exit(0)  # empty chunk — no work for this task
"""


def get_chunk(items: list, task_id: int, num_tasks: int) -> list:
    """Return the slice of items assigned to task_id out of num_tasks tasks.

    Uses ceiling division so every item is covered across all tasks.
    Returns an empty list when task_id >= len(items).
    """
    n = len(items)
    if n == 0 or task_id >= n:
        return []
    chunk_size = -(-n // num_tasks)  # ceiling division: ceil(n / num_tasks)
    start = task_id * chunk_size
    end = min(start + chunk_size, n)
    return items[start:end]


def read_lines(path: str) -> list:
    """Read non-empty, non-comment lines from a text file."""
    lines = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith('#'):
                lines.append(line)
    return lines
