#!/usr/bin/env python3
"""
fix_numpy_deprecations.py
==========================
Fixes ALL deprecated NumPy type aliases in the prune_voc/lib directory
that were removed in NumPy 1.24+.

Aliases fixed:
  np.bool    -> bool
  np.int     -> int
  np.float   -> float
  np.complex -> complex
  np.object  -> object
  np.str     -> str

Run this INSIDE the Docker container:
    python fix_numpy_deprecations.py

It is safe to run multiple times (idempotent).
"""

import os
import re
import sys

# ── Config ────────────────────────────────────────────────────────────────
# Root to search — adjust if your layout differs
SEARCH_ROOTS = [
    "/workspace/prune_voc/lib",
    "/workspace/prune_voc",        # catches top-level scripts too
]

# Map of exact regex pattern -> replacement
# We use word boundaries (\b) so "np.boolean" is NOT touched,
# only the exact deprecated aliases.
REPLACEMENTS = [
    # Must be ordered longest-first where there could be prefix overlap
    (r'np\.bool\b',    'bool'),
    (r'np\.int\b',     'int'),
    (r'np\.float\b',   'float'),
    (r'np\.complex\b', 'complex'),
    (r'np\.object\b',  'object'),
    (r'np\.str\b',     'str'),
]

# Pre-compile all patterns
COMPILED = [(re.compile(pat), repl) for pat, repl in REPLACEMENTS]

# ── Helpers ───────────────────────────────────────────────────────────────

def fix_file(path: str) -> int:
    """
    Applies all replacements to a single file.
    Returns the number of substitutions made (0 if file unchanged).
    """
    try:
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            original = f.read()
    except Exception as e:
        print(f"  [SKIP] Cannot read {path}: {e}")
        return 0

    fixed = original
    total_subs = 0
    for pattern, repl in COMPILED:
        fixed, n = pattern.subn(repl, fixed)
        total_subs += n

    if total_subs > 0:
        with open(path, 'w', encoding='utf-8') as f:
            f.write(fixed)

    return total_subs


def walk_and_fix(root: str):
    """Walk root recursively, fix every .py file found."""
    if not os.path.exists(root):
        print(f"[WARNING] Path does not exist, skipping: {root}")
        return 0, 0

    files_changed = 0
    subs_total    = 0

    for dirpath, dirnames, filenames in os.walk(root):
        # Skip compiled Python cache
        dirnames[:] = [d for d in dirnames if d != '__pycache__']

        for fname in filenames:
            if not fname.endswith('.py'):
                continue
            fpath = os.path.join(dirpath, fname)
            n = fix_file(fpath)
            if n > 0:
                print(f"  Fixed {n:3d} occurrence(s) in {fpath}")
                files_changed += 1
                subs_total    += n

    return files_changed, subs_total


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  NumPy deprecation fixer")
    print("=" * 60)

    total_files = 0
    total_subs  = 0

    for root in SEARCH_ROOTS:
        print(f"\nSearching: {root}")
        f, s = walk_and_fix(root)
        total_files += f
        total_subs  += s

    print()
    print("=" * 60)
    if total_subs == 0:
        print("  Nothing to fix — all files already clean.")
    else:
        print(f"  Done. {total_subs} substitution(s) across {total_files} file(s).")
    print("=" * 60)

    # Quick verification — grep for any remaining instances
    print("\nVerifying no deprecated aliases remain...")
    remaining = []
    for root in SEARCH_ROOTS:
        if not os.path.exists(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d != '__pycache__']
            for fname in filenames:
                if not fname.endswith('.py'):
                    continue
                fpath = os.path.join(dirpath, fname)
                try:
                    with open(fpath, 'r', encoding='utf-8', errors='replace') as f:
                        content = f.read()
                    for pattern, _ in COMPILED:
                        if pattern.search(content):
                            remaining.append(fpath)
                            break
                except Exception:
                    pass

    if remaining:
        print(f"  [WARNING] {len(remaining)} file(s) still contain deprecated aliases:")
        for p in remaining:
            print(f"    {p}")
    else:
        print("  All clean. You can run test_net.py now.")


if __name__ == '__main__':
    main()