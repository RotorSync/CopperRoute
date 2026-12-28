#!/usr/bin/env python3
"""#382 E7: run the bare-__main__ test scripts and aggregate their exit codes.

The suite is 100+ standalone `if __name__ == "__main__": sys.exit(main())`
scripts (0 = pass, non-zero = fail). This runner discovers them, runs each as
`python3 tests/test_*.py` from the repo root (so the sys.path / kicad_files
conventions hold), and reports a pass/fail/skip summary. Exit code is 0 iff
every non-skipped test passed -- the same convention the individual scripts use.

Usage:
    python3 tests/run_all.py                 # run everything
    python3 tests/run_all.py --fast          # skip integration (CLI/board) tests
    python3 tests/run_all.py pad via         # only files whose name matches a term
    python3 tests/run_all.py --list          # print classification, run nothing
    python3 tests/run_all.py --timeout 300   # per-test timeout (seconds)
    python3 tests/run_all.py -j 1            # serial (default: min(10, CPU count))
    python3 tests/run_all.py --shard 3/50    # one of 50 duration-balanced slices
    python3 tests/run_all.py --durations-out d.json   # per-test wall seconds
    python3 tests/run_all.py --inproc        # warm in-process pool for eligible files

Scheduling is longest-job-first: measured per-test times from a local cache
(`.run_all_timings.json` in the system temp dir, keyed by the resolved tests
directory) are used when present, with the committed durations table and then
file size as cold-start proxies. The cache is written atomically after a run.

`--inproc` is opt-in (the default stays isolated subprocesses). Only pure
`unittest.main()` files that pass a conservative AST check are run inside a
persistent worker pool; every non-zero/exception/timeout automatically re-runs
in an isolated subprocess, so shared worker state can never manufacture a
failure. `--no-inproc` is accepted for explicit opt-out.

A `--shard` run ends with a `DURATIONS: {...}` line (wall seconds of each
test that passed or timed out); tests/stress/modal_suite/run_all_modal.py
--write-durations gathers those into tests/run_all_durations.json, which
`--shard` balances on once it is committed.

A test is "integration" (slow; skipped by --fast) if its source shells out --
it imports run_utils or uses subprocess. That auto-classification needs no
maintained list.

Each test runs with TMPDIR/TEMP/TMP pointed at a scratch dir of its own, which
is removed when it ends: `tempfile` honours those variables in the test and in
every child it spawns, so whatever a test forgets to clean up goes with it
(a full local run used to leave ~525 fixture copies, ~220 MB, in the system
temp dir). Run a single test directly to keep its temp output for a look.
"""
import argparse
import ast
import glob
import importlib
import io
import json
import math
import os
import queue
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import types

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TESTS_DIR)

# Runner/helper modules that match test_*.py? None do, but be explicit.
_EXCLUDE = {'run_all.py', 'run_utils.py', 'run_doc_examples.py', 'conftest.py', 'synth.py'}

_INTEGRATION_MARKERS = ('import run_utils', 'from run_utils', 'subprocess')

#: A test may declare a module-level `RUN_ALL_FAST_OK = True` to opt OUT of the
#: auto-classification above. Read from the SOURCE, not by importing (importing
#: a test runs it) -- same convention as RUN_ALL_TIMEOUT below.
#:
#: The markers are a PROXY for "slow because it shells out", and the proxy has
#: a false-positive class: a fast unit test that makes one cheap `git ls-files`
#: call to identify the TRACKED board corpus (run_utils.corpus_boards). That is
#: milliseconds, not a CLI/board integration run. Without an override, adopting
#: that helper silently drops a test out of `--fast` -- which is exactly what
#: happened to test_run8_locked_contact.py: it went from RUNNING under --fast
#: to being skipped, so a red appeared to have been fixed partly by the test no
#: longer running there. Measured: both opt-out users take ~4 s.
#:
#: Use it only when the shelling-out really is cheap; a test that drives a
#: routing chain belongs in the integration bucket whatever it imports.
_FAST_OK_MARKER = re.compile(r'^RUN_ALL_FAST_OK\s*=\s*True\s*$', re.M)

# A test exits with this when it CANNOT run -- a fixture it needs is absent --
# as distinct from passing. 77 is the autotools convention. Before this, a test
# that printed "SKIP: ..." and exited 0 was indistinguishable from a green one,
# which is how a headline acceptance test reported PASS on every clone while
# asserting nothing. A self-skip gets its own bucket and never counts as a pass.
SKIP_EXIT = 77

#: A test may declare its own budget with a module-level
#: `RUN_ALL_TIMEOUT = <seconds>`. Read from the SOURCE, not by importing --
#: importing a test runs it.
#:
#: Why this exists: three tests carried internal budgets ABOVE this runner's
#: cap (test_compare_seeds sets timeout=3600 on its own subprocess,
#: test_obstacle_map_balance 1200) and were killed at 600 s before their own
#: internal limit could fire -- so they produced no partial result and no
#: diagnosis, and a machine-speed fact was reported as a code fact. Measured:
#: test_obstacle_map_balance passes ALONE in 681 s with all 18 checks green.
#:
#: A declared budget is a claim the test makes about itself, in the test,
#: where the next reader will look. Raising the GLOBAL --timeout instead
#: would hide a genuinely hung test behind the slow ones.
_BUDGET_RE = re.compile(r'^RUN_ALL_TIMEOUT\s*=\s*([0-9.]+)', re.M)


#: A test may declare `RUN_ALL_PARTS = N` (read from the source, like
#: RUN_ALL_TIMEOUT): it then runs as N units, `name.py[i/N]`, each invoked
#: with `--part i/N` under the test's own budget, and they shard like any
#: other test. It is for a test of independent rows whose length alone sets
#: the floor of every fan-out: test_placement_ab ran 2364 s of a 2405 s
#: slowest shard, against a 194 s mean over 50.
_PARTS_RE = re.compile(r'^RUN_ALL_PARTS\s*=\s*([0-9]+)', re.M)
# Joins a file to its part in a unit; no path contains it.
_PART_SEP = '::'


def _declared_parts(path):
    try:
        with open(path, encoding='utf-8', errors='replace') as f:
            m = _PARTS_RE.search(f.read())
    except OSError:
        return 1
    return max(1, int(m.group(1))) if m else 1


def unit_file(unit):
    """The test file a unit runs."""
    return unit.split(_PART_SEP, 1)[0]


def unit_name(unit):
    """What a unit is called in every line, summary and durations table."""
    f, _, part = unit.partition(_PART_SEP)
    return os.path.basename(f) + (f'[{part}]' if part else '')


def unit_argv(unit):
    """The arguments a unit's test is run with."""
    _, _, part = unit.partition(_PART_SEP)
    return ['--part', part] if part else []


def _declared_budget(path, default):
    try:
        with open(path, encoding='utf-8', errors='replace') as f:
            m = _BUDGET_RE.search(f.read())
    except OSError:
        return default
    return max(float(m.group(1)), default) if m else default



def is_integration(path: str) -> bool:
    try:
        src = open(path, encoding='utf-8').read()
    except OSError:
        return False
    if _FAST_OK_MARKER.search(src):
        return False       # declared fast despite a marker; see _FAST_OK_MARKER
    return any(m in src for m in _INTEGRATION_MARKERS)


# ---------------------------------------------------------------------------
# Longest-job-first timing cache and ordering.
#
# The cache lives in the system temp dir (NOT in the repo: tests/run_all.py is
# copied over a clean checkout and a local run must not dirty it). It is a
# tiny JSON object keyed by the resolved tests directory so two checkouts on
# the same machine cannot price each other's tests, and it is replaced in one
# atomic os.replace so a killed runner can never leave half a JSON document.
# ---------------------------------------------------------------------------

def timings_cache_path():
    return os.path.join(tempfile.gettempdir(), '.run_all_timings.json')


def _timings_key():
    return os.path.realpath(TESTS_DIR)


def _read_cache_file(path):
    try:
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
    except (OSError, ValueError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


def _clean_timing_table(table):
    out = {}
    if not isinstance(table, dict):
        return out
    for k, v in table.items():
        if not isinstance(k, str):
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        f = float(v)
        if math.isfinite(f) and f >= 0:
            # A very fast test rounds to 0.0 at tenths of a second; keep it in
            # the cache at our finest useful resolution instead of dropping it.
            out[k] = max(f, 0.001)
    return out


def load_timings_cache(path=None):
    """{unit name: seconds} for this tests dir, or {} if missing/corrupt."""
    path = path or timings_cache_path()
    data = _read_cache_file(path)
    return _clean_timing_table(data.get(_timings_key()))


def save_timings_cache(timings, path=None):
    """Merge this run's timings into the cache and replace it atomically.

    Corrupt/unreadable cache files, and atomic-write failures (read-only temp
    dir, racing writer, etc.), are ignored: a timing hint must never break a
    test run. Other repos' entries already in the file are preserved.
    """
    path = path or timings_cache_path()
    key = _timings_key()
    clean_new = _clean_timing_table(timings)
    if not clean_new:
        return
    directory = os.path.dirname(path) or '.'
    try:
        existing = _read_cache_file(path)
        table = _clean_timing_table(existing.get(key))
        table.update(clean_new)
        existing[key] = {k: round(v, 3) for k, v in table.items()}
        fd, tmp = tempfile.mkstemp(prefix='.run_all_timings.',
                                   suffix='.tmp', dir=directory)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                json.dump(existing, f, indent=0, sort_keys=True)
                f.write('\n')
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    except OSError:
        return


def _cold_start_cost(unit):
    """Larger files first when neither timing source knows a test."""
    try:
        size = os.path.getsize(unit_file(unit))
    except OSError:
        size = 1
    return float(max(1, size))


def ljf_order(tests, local_timings=None, known_durations=None):
    """Order tests slowest-first: local cache, committed table, file size.

    Deterministic: ties break by unit name. Tests with a measured time always
    precede tests that only have a size proxy, since a tiny file can be very
    slow and a large one can be import-heavy but quick.
    """
    local_timings = local_timings or {}
    known_durations = known_durations or {}

    def cost(unit):
        name = unit_name(unit)
        v = local_timings.get(name)
        if v is not None and math.isfinite(v) and v > 0:
            return (1, float(v))
        v = known_durations.get(name)
        if v is not None and math.isfinite(v) and v > 0:
            return (1, float(v))
        return (0, _cold_start_cost(unit))

    return sorted(tests, key=lambda u: (-cost(u)[0], -cost(u)[1], unit_name(u)))


# ---------------------------------------------------------------------------
# Conservative AST eligibility for the optional --inproc worker pool.
#
# In process execution is opt-in because a worker is a long-lived Python
# process: module globals, sys.modules, signal handlers and leftover threads
# persist between tasks. We only admit the narrow, overwhelmingly common
# shape: a single `unittest.main(...)` __main__ guard, no environment/argv/
# cwd mutation, no exit/audit-hook/signal/thread/multiprocessing use, and no
# executable module-level work beyond imports, definitions, constants, and
# sys.path setup. EVERYTHING else stays on the isolated subprocess path. An
# admitted test that fails, raises, exits non-zero or times out is still
# re-run in a fresh subprocess (the worker recycles), so a polluted worker can
# never turn a red test green or a green test red.
# ---------------------------------------------------------------------------

_INPROC_ALWAYS_FORBIDDEN = {
    'os.chdir', 'os.putenv', 'os.unsetenv', 'os.system', 'os.popen',
    'os.fork', 'os.forkpty', 'os._exit', 'os.execl', 'os.execle',
    'os.execlp', 'os.execlpe', 'os.execv', 'os.execve', 'os.execvp',
    'os.execvpe', 'os.spawnl', 'os.spawnle', 'os.spawnlp', 'os.spawnlpe',
    'os.spawnv', 'os.spawnve', 'os.spawnvp', 'os.spawnvpe',
    'os.chroot', 'os.setsid',
    'sys.exit', 'sys.addaudithook', 'sys.settrace', 'sys.setprofile',
    'sys.set_asyncgen_hooks',
    'signal.signal', 'signal.setitimer', 'signal.alarm', 'signal.pthread_sigmask',
    'atexit.register', 'exit', 'quit', 'input',
    'threading.Thread', 'threading.Timer', '_thread.start_new_thread',
    'multiprocessing.Process', 'multiprocessing.Pool',
    'concurrent.futures.ProcessPoolExecutor', 'concurrent.futures.ThreadPoolExecutor',
}

_INPROC_FORBIDDEN_PREFIXES = (
    'threading.', 'multiprocessing.', 'concurrent.futures.',
    '_thread.', 'signal.', 'atexit.',
)

_INPROC_SYSPATH_CALLS = {
    'sys.path.insert', 'sys.path.append', 'sys.path.extend',
}


def _inproc_aliases(tree):
    """Map imported local names to dotted module paths for call resolution."""
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                aliases[a.asname or a.name.split('.')[0]] = a.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ''
            for a in node.names:
                if a.name != '*':
                    aliases[a.asname or a.name] = (mod + '.' + a.name).strip('.')
    return aliases


def _dotted(node, aliases):
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value, aliases)
        return base + '.' + node.attr if base else None
    if isinstance(node, ast.Subscript):
        return _dotted(node.value, aliases)
    return None


def _inproc_main_guard(node):
    if not isinstance(node, ast.If):
        return False
    test = node.test
    return (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name)
            and test.left.id == '__name__' and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Eq) and len(test.comparators) == 1
            and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value == '__main__')


_INPROC_SAFE_PATH_CALLS = {
    'os.path.join', 'os.path.dirname', 'os.path.abspath', 'os.path.realpath',
    'os.path.normpath', 'os.path.expanduser', 'os.fspath', 'str',
}


def _inproc_syspath_call(node, aliases):
    return (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
            and _dotted(node.value.func, aliases) in _INPROC_SYSPATH_CALLS)


def _inproc_path_preamble_stmt(node, aliases):
    """sys.path setup, including the common loop/if wrappers around it."""
    if _inproc_syspath_call(node, aliases):
        return True
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if not all(isinstance(t, ast.Name) for t in targets):
            return False
        value = node.value
        if value is None:
            return True
        for sub in ast.walk(value):
            if isinstance(sub, ast.Call):
                f = _dotted(sub.func, aliases)
                if f not in _INPROC_SAFE_PATH_CALLS:
                    return False
        return True
    if isinstance(node, ast.If):
        body = list(node.body) + list(node.orelse)
        return all(_inproc_path_preamble_stmt(b, aliases) for b in body)
    if isinstance(node, ast.For) and not node.orelse:
        for sub in ast.walk(node.iter):
            if isinstance(sub, ast.Call):
                f = _dotted(sub.func, aliases)
                if f not in _INPROC_SAFE_PATH_CALLS:
                    return False
        return all(_inproc_path_preamble_stmt(b, aliases) for b in node.body)
    return False


def _inproc_top_level_allowed(node, aliases):
    if _inproc_main_guard(node):
        return True
    if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef,
                         ast.AsyncFunctionDef, ast.ClassDef, ast.Assign,
                         ast.AnnAssign, ast.Pass)):
        return True
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) \
            and isinstance(node.value.value, str):
        return True
    if _inproc_path_preamble_stmt(node, aliases):
        return True
    return False


def is_inproc_eligible(path):
    """True only for the conservative, side-effect-free unittest.main shape."""
    try:
        with open(path, encoding='utf-8', errors='replace') as f:
            src = f.read()
        tree = ast.parse(src, filename=path)
    except (OSError, SyntaxError, ValueError):
        return False

    aliases = _inproc_aliases(tree)
    mains = [n for n in tree.body if _inproc_main_guard(n)]
    if len(mains) != 1:
        return False
    body = mains[0].body
    if len(body) != 1:
        return False
    call = body[0]
    if not (isinstance(call, ast.Expr) and isinstance(call.value, ast.Call)
            and _dotted(call.value.func, aliases) == 'unittest.main'):
        return False
    if any(k.arg == 'exit' and isinstance(k.value, ast.Constant)
           and k.value.value is False for k in call.value.keywords):
        # exit=False returns results instead of sys.exit(); harmless to run,
        # but its exit status is always 0 so keep it subprocess-exact anyway.
        return False

    # Module-level shape: only imports/defs/constants/sys.path preamble.
    for node in tree.body:
        if not _inproc_top_level_allowed(node, aliases):
            return False

    # No top-level subprocess invocation (calls inside methods are fine).
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                             ast.Import, ast.ImportFrom)):
            continue
        if _inproc_main_guard(node):
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                f = _dotted(sub.func, aliases) or ''
                if f == 'subprocess' or f.startswith('subprocess.') \
                        or f in ('open', 'os.remove', 'os.unlink', 'os.rename',
                                 'os.replace', 'os.makedirs', 'os.mkdir',
                                 'os.rmdir', 'os.chmod', 'os.utime') \
                        or f.startswith('shutil.'):
                    return False

    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.Delete, ast.AugAssign)):
            targets = node.targets if hasattr(node, 'targets') else [node.target]
            for target in targets:
                base = _dotted(target, aliases) or ''
                if base == 'os.environ' or base.startswith('os.environ.') \
                        or base == 'os.environb' or base.startswith('os.environb.') \
                        or base == 'sys.argv' or base.startswith('sys.argv.'):
                    return False
        if isinstance(node, ast.Call):
            f = _dotted(node.func, aliases)
            if not f:
                continue
            if f in _INPROC_ALWAYS_FORBIDDEN:
                return False
            if f.startswith(_INPROC_FORBIDDEN_PREFIXES):
                return False
            if (f.startswith('os.environ.') or f.startswith('os.environb.')) \
                    and f.rsplit('.', 1)[-1] not in ('get', 'copy', '__getitem__'):
                return False
            if f.startswith('sys.argv.'):
                return False
    return True


def discover(filters):
    files = sorted(glob.glob(os.path.join(TESTS_DIR, 'test_*.py')))
    out = []
    for f in files:
        if os.path.basename(f) in _EXCLUDE:
            continue
        if filters and not any(term in os.path.basename(f) for term in filters):
            continue
        n = _declared_parts(f)
        out.extend([f] if n == 1 else
                   [f'{f}{_PART_SEP}{i}/{n}' for i in range(n)])
    return out


#: Measured per-test wall seconds, {file name: seconds}, from a fan-out run
#: (run_all_modal.py --write-durations). Read by `shard`; regenerate it when
#: the suite's cost shape moves -- a stale entry only makes a shard a little
#: less even, never wrong.
DURATIONS_FILE = os.path.join(TESTS_DIR, 'run_all_durations.json')


def load_durations(path=DURATIONS_FILE):
    """{test file name: seconds}, or {} when there is no usable table."""
    try:
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: float(v) for k, v in data.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)}


def estimated_costs(tests, durations, fast=False):
    """{test path: seconds} for balancing. A test the table knows costs what
    it measured; one it does not is priced at the median of the known tests
    of its kind (integration or unit), or of all known tests when its kind has
    none. Under --fast an integration test is skipped, so it costs 0 -- pricing
    it would pile the unit tests onto whichever shards drew no heavy ones."""
    kind = {f: is_integration(unit_file(f)) for f in tests}
    known = {True: [], False: []}
    for f in tests:
        name = unit_name(f)
        if name in durations:
            known[kind[f]].append(durations[name])

    def median(xs):
        xs = sorted(xs)
        return xs[len(xs) // 2] if xs else 1.0
    fallback = {k: median(v or known[True] + known[False]) for k, v in known.items()}
    return {f: (0.0 if fast and kind[f] else
                durations.get(unit_name(f), fallback[kind[f]]))
            for f in tests}


def shard(tests, index, count, durations=None, fast=False):
    """The `index`-th of `count` disjoint slices of `tests` (0-based index).

    With a `durations` table ({file name: seconds}) the slices are BALANCED:
    longest first, each test onto the shard with the least time so far (LPT).
    The wall-clock of a fan-out is its slowest shard, and a strided split
    measured 2462 s on one shard against a 195 s mean, because cost is nothing
    like uniform across files. A test the table does not know is priced at the
    median of the known tests of its kind (integration or unit). Deterministic:
    ties go to the lowest shard index, tests are taken in (-seconds, name)
    order, and each shard lists its tests by name. Without a table it is the
    strided split below.

    STRIDED (`tests[index::count]`), not contiguous blocks, and that is the
    whole point: `discover` returns the list SORTED BY NAME, so adjacent
    entries are the related-and-similarly-priced ones (a `test_908_*` family
    costs about the same as its siblings). Contiguous blocks would pile one
    family onto one shard and hand the neighbours nothing, so the slowest
    shard -- which is the wall-clock of the whole fan-out -- would be set by
    whichever block happened to hold the integration tests. Striding spreads
    each family across every shard.

    The union of all `count` shards is exactly `tests`, with no overlap, for
    any `count` -- including `count` > `len(tests)`, where the tail shards are
    empty. An empty shard is a legitimate result, NOT "no tests matched": a
    50-way fan-out over 30 files must report 20 empty shards green rather
    than failing 20 times.
    """
    if not durations:
        return tests[index::count]
    cost = estimated_costs(tests, durations, fast)
    loads = [0.0] * count
    mine = []
    for f in sorted(tests, key=lambda f: (-cost[f], unit_name(f))):
        j = min(range(count), key=lambda k: (loads[k], k))
        loads[j] += cost[f]
        if j == index:
            mine.append(f)
    return sorted(mine)


def _parse_shard(spec):
    """`"I/N"` -> `(I, N)`, 0-based and validated.

    Refuses out-of-range rather than silently clamping: a driver that computes
    a shard index wrong would otherwise run shard 0 fifty times and report a
    green suite that never ran 49/50ths of the tests.
    """
    try:
        i_s, n_s = spec.split('/', 1)
        i, n = int(i_s), int(n_s)
    except (ValueError, AttributeError):
        raise argparse.ArgumentTypeError(
            f'--shard wants "I/N" (0-based), got {spec!r}')
    if n < 1:
        raise argparse.ArgumentTypeError(f'--shard count must be >= 1, got {n}')
    if not (0 <= i < n):
        raise argparse.ArgumentTypeError(
            f'--shard index {i} is out of range for {n} shard(s) (want 0..{n - 1})')
    return i, n


# ---------------------------------------------------------------------------
# Persistent in-process worker pool (--inproc).
#
# Each worker is a fresh child interpreter of THIS script launched with a
# hidden flag (so it gets the same -X utf8 mode as a test subprocess), plus a
# per-task capture file for real stdout/stderr (including writes a test's own
# child processes make directly to fd 1/2). Initialization pre-imports numpy,
# grid_router and kicad_parser where available, then restores sys.path so a
# test never sees paths it would not see when run as a script.
#
# A worker runs one job at a time. Eligible jobs execute the unittest file
# with __name__ == '__main__' in-process; ANY non-zero exit, exception or
# timeout re-runs that unit in an isolated subprocess (inside the worker for a
# normal failure, in a replacement worker after a hard timeout). A dirty
# worker asks to be recycled after a fallback. If the pool itself cannot
# start or repeatedly dies before becoming ready, the scheduler returns the
# unrun units and main runs them through the original subprocess path.
# ---------------------------------------------------------------------------

_INPROC_WORKER_FLAG = '--_run_all_inproc_worker'
_INPROC_PREIMPORTS = ('numpy', 'grid_router', 'kicad_parser')


def _worker_text_stream(fd):
    return io.TextIOWrapper(io.FileIO(fd, 'w', closefd=False),
                            encoding='utf-8', errors='replace',
                            write_through=True, line_buffering=True)


def _worker_input_stream(fd):
    return io.TextIOWrapper(io.FileIO(fd, 'r', closefd=False),
                            encoding='utf-8', errors='replace')


def _inproc_worker_setup(root, tests_dir):
    """Warm the interpreter without leaving extra paths on sys.path."""
    saved_path = list(sys.path)
    try:
        for path in (tests_dir, root, os.path.join(root, 'rust_router'),
                     os.path.join(root, 'py_router'),
                     os.path.join(root, 'py_placer'),
                     os.path.join(root, 'py_tools')):
            if path and os.path.isdir(path) and path not in sys.path:
                sys.path.insert(0, path)
        for name in _INPROC_PREIMPORTS:
            try:
                importlib.import_module(name)
            except Exception:
                pass
    finally:
        sys.path[:] = saved_path


def _run_test_subprocess_worker(job):
    """The isolated subprocess run, executed by a worker for an ineligible
    unit or as the fallback after a failed/timed-out in-process attempt."""
    tdir = job['tdir']
    env = dict(os.environ, TMPDIR=tdir, TEMP=tdir, TMP=tdir)
    cmd = [sys.executable, '-X', 'utf8', job['path']] + list(job.get('argv') or [])
    try:
        r = subprocess.run(cmd, cwd=job.get('cwd', ROOT),
                           capture_output=True, text=True,
                           encoding='utf-8', errors='replace',
                           timeout=job.get('budget'), env=env)
    except subprocess.TimeoutExpired:
        return {'kind': 'timeout'}
    except OSError as exc:
        return {'kind': 'result', 'rc': 1, 'stdout': '',
                'stderr': '%s: %s' % (type(exc).__name__, exc)}
    return {'kind': 'result', 'rc': r.returncode,
            'stdout': r.stdout or '', 'stderr': r.stderr or ''}


def _exec_test_inproc(job):
    """Execute one unittest.main() file inside this worker and capture it."""
    path = job['path']
    tdir = job['tdir']
    argv = job.get('argv') or []
    root = job.get('cwd', ROOT)
    old_env = dict(os.environ)
    old_argv = list(sys.argv)
    old_path = list(sys.path)
    old_cwd = os.getcwd()
    old_tempdir = tempfile.tempdir
    old_main = sys.modules.get('__main__')
    saved_fd1 = saved_fd2 = None
    out_path = err_path = None
    rc = 0
    started = time.time()
    try:
        os.environ['TMPDIR'] = tdir
        os.environ['TEMP'] = tdir
        os.environ['TMP'] = tdir
        tempfile.tempdir = None
        if old_cwd != root:
            os.chdir(root)
        sys.argv = [path] + list(argv)
        script_dir = os.path.dirname(os.path.abspath(path))
        sys.path = [script_dir] + [x for x in old_path if x != script_dir]

        mod = types.ModuleType('__main__')
        mod.__file__ = path
        mod.__spec__ = None
        mod.__package__ = None
        mod.__builtins__ = __builtins__
        sys.modules['__main__'] = mod

        saved_fd1 = os.dup(1)
        saved_fd2 = os.dup(2)
        out_fd, out_path = tempfile.mkstemp(prefix='.inproc_out_', dir=tdir)
        err_fd, err_path = tempfile.mkstemp(prefix='.inproc_err_', dir=tdir)
        os.dup2(out_fd, 1)
        os.dup2(err_fd, 2)
        os.close(out_fd)
        os.close(err_fd)
        sys.stdout = _worker_text_stream(1)
        sys.stderr = _worker_text_stream(2)
        sys.stdin = _worker_input_stream(0)

        try:
            with open(path, encoding='utf-8', errors='replace') as fh:
                src = fh.read()
            code = compile(src, path, 'exec')
            exec(code, mod.__dict__)
        except SystemExit as exc:
            c = exc.code
            if c is None:
                rc = 0
            elif isinstance(c, int):
                rc = int(c)
            else:
                print(c, file=sys.stderr)
                rc = 1
        except BaseException:
            traceback.print_exc(file=sys.stderr)
            rc = 1
        finally:
            for stream in (sys.stdout, sys.stderr):
                try:
                    stream.flush()
                except Exception:
                    pass
    finally:
        if saved_fd1 is not None:
            try:
                os.dup2(saved_fd1, 1)
            except OSError:
                pass
            try:
                os.close(saved_fd1)
            except OSError:
                pass
        if saved_fd2 is not None:
            try:
                os.dup2(saved_fd2, 2)
            except OSError:
                pass
            try:
                os.close(saved_fd2)
            except OSError:
                pass
        try:
            sys.stdout = _worker_text_stream(1)
            sys.stderr = _worker_text_stream(2)
            sys.stdin = _worker_input_stream(0)
        except Exception:
            pass
        sys.argv[:] = old_argv
        sys.path[:] = old_path
        try:
            os.chdir(old_cwd)
        except OSError:
            pass
        os.environ.clear()
        os.environ.update(old_env)
        tempfile.tempdir = old_tempdir
        if old_main is not None:
            sys.modules['__main__'] = old_main
        else:
            sys.modules.pop('__main__', None)
    stdout = stderr = ''
    for p in (out_path, err_path):
        if not p:
            continue
        try:
            with open(p, 'rb') as fh:
                data = fh.read().decode('utf-8', errors='replace')
        except OSError:
            data = ''
        try:
            os.unlink(p)
        except OSError:
            pass
        if p == out_path:
            stdout = data
        else:
            stderr = data
    return {'kind': 'result', 'rc': rc, 'stdout': stdout, 'stderr': stderr,
            'elapsed': time.time() - started}


def _inproc_worker_handle(job):
    if job.get('mode') == 'inproc':
        res = _exec_test_inproc(job)
        if res.get('kind') == 'result' and res.get('rc') == 0:
            return {'kind': 'result', 'rc': 0,
                    'stdout': res.get('stdout', ''),
                    'stderr': res.get('stderr', ''),
                    'recycle': False}
        fb = _run_test_subprocess_worker(job)
        fb['recycle'] = True
        fb['fallback_after_inproc'] = True
        return fb
    res = _run_test_subprocess_worker(job)
    res['recycle'] = False
    return res


def _inproc_worker_main(argv):
    root = argv[0] if len(argv) > 0 else ROOT
    tests_dir = argv[1] if len(argv) > 1 else TESTS_DIR
    try:
        proto_in_fd = os.dup(0)
        proto_out_fd = os.dup(1)
        proto_in = os.fdopen(proto_in_fd, 'r', encoding='utf-8',
                             errors='replace', newline='\n')
        proto_out = os.fdopen(proto_out_fd, 'w', encoding='utf-8',
                              errors='replace', buffering=1)
        devnull_in = os.open(os.devnull, os.O_RDONLY)
        os.dup2(devnull_in, 0)
        os.close(devnull_in)
        devnull_out = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull_out, 1)
        os.dup2(devnull_out, 2)
        os.close(devnull_out)
    except OSError:
        return 2
    sys.stdin = _worker_input_stream(0)
    sys.stdout = _worker_text_stream(1)
    sys.stderr = _worker_text_stream(2)
    _inproc_worker_setup(root, tests_dir)
    try:
        proto_out.write(json.dumps({'event': 'ready'}) + '\n')
        proto_out.flush()
    except OSError:
        return 0
    while True:
        try:
            line = proto_in.readline()
        except OSError:
            break
        if not line:
            break
        try:
            job = json.loads(line)
        except ValueError:
            continue
        if job.get('cmd') == 'stop':
            break
        res = _inproc_worker_handle(job)
        try:
            proto_out.write(json.dumps(res, ensure_ascii=True) + '\n')
            proto_out.flush()
        except OSError:
            break
        if res.get('recycle'):
            break
    return 0


def _spawn_inproc_worker(wid, event_q):
    cmd = [sys.executable, '-X', 'utf8', os.path.abspath(__file__),
           _INPROC_WORKER_FLAG, ROOT, TESTS_DIR]
    try:
        proc = subprocess.Popen(
            cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=None, text=True, encoding='utf-8', errors='replace',
            bufsize=1)
    except OSError:
        return None

    def reader():
        try:
            while True:
                line = proc.stdout.readline()
                if not line:
                    break
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                event_q.put((wid, 'msg', msg))
        except Exception:
            pass
        finally:
            event_q.put((wid, 'eof', None))

    threading.Thread(target=reader, name='inproc-reader-%d' % wid,
                     daemon=True).start()
    return {'id': wid, 'proc': proc, 'ready': False}


def _stop_inproc_worker(worker, force=False):
    if worker is None:
        return
    proc = worker['proc']
    if not force and proc.poll() is None and proc.stdin is not None:
        try:
            proc.stdin.write(json.dumps({'cmd': 'stop'}) + '\n')
            proc.stdin.flush()
        except Exception:
            pass
    try:
        if proc.stdin is not None:
            proc.stdin.close()
    except Exception:
        pass
    if force and proc.poll() is None:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=0.5 if force else 1.0)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=0.5)
        except Exception:
            pass
    try:
        if proc.stdout is not None:
            proc.stdout.close()
    except Exception:
        pass


def run_inproc_pool(units, jobs, scratch_root, default_timeout, report):
    """Run `units` through a persistent worker pool. Returns units not run.

    Non-empty return means the pool could not be used cleanly; the caller
    runs those units through the ordinary isolated subprocess path.
    """
    pending = []
    any_inproc = False
    for unit in units:
        path = unit_file(unit)
        mode = 'inproc' if is_inproc_eligible(path) else 'subproc'
        any_inproc = any_inproc or mode == 'inproc'
        pending.append({'unit': unit, 'path': path, 'name': unit_name(unit),
                        'budget': _declared_budget(path, default_timeout),
                        'argv': unit_argv(unit), 'mode': mode})
    if not any_inproc:
        return list(units)
    from collections import deque
    pending = deque(pending)
    event_q = queue.Queue()
    workers = {}
    active = {}
    wid_next = [0]
    target = min(max(1, jobs), len(pending)) if pending else 0
    startup_failures = 0
    fatal = False
    reported = set()
    remaining = []

    def spawn_one():
        wid = wid_next[0]
        wid_next[0] += 1
        w = _spawn_inproc_worker(wid, event_q)
        if w is None:
            return False
        workers[wid] = w
        return True

    def emit(job, res, t0):
        name = job['name']
        budget = job['budget']
        if res.get('kind') == 'timeout':
            ok, line = ('timeout', budget), (
                f'TIME  {name}  (timeout after {budget:.0f}s -- NOT a failed '
                f'assertion; re-run it alone before treating it as one)')
        else:
            ok, line = _classify_result(
                name, budget, res.get('rc', 1),
                res.get('stdout', ''), res.get('stderr', ''))
        report(job['unit'], name, budget, ok, line, time.time() - t0)
        reported.add(job['unit'])

    try:
        while not fatal:
            for _ in range(target):
                if len(workers) >= target or (not pending and not active):
                    break
                if not spawn_one():
                    fatal = True
                    break
            if fatal:
                break
            # Dispatch to idle ready workers, one job each.
            for wid, w in list(workers.items()):
                if wid in active or not w['ready'] or not pending:
                    continue
                job = pending.popleft()
                tdir = tempfile.mkdtemp(prefix='t', dir=scratch_root)
                full = dict(job)
                full['tdir'] = tdir
                full['cwd'] = ROOT
                try:
                    w['proc'].stdin.write(json.dumps(full, ensure_ascii=True) + '\n')
                    w['proc'].stdin.flush()
                except Exception:
                    pending.appendleft(job)
                    workers.pop(wid, None)
                    _stop_inproc_worker(w, force=True)
                    continue
                # An in-process test is killed by us at its budget. A
                # subprocess-mode job (ineligible or fallback) lets the worker's
                # own subprocess.run(timeout=budget) return TimeoutExpired
                # first, so our kill deadline carries a small grace period.
                budget = max(0.0, job['budget'])
                grace = 0.0 if job['mode'] == 'inproc' else min(
                    10.0, max(2.0, budget * 0.1))
                active[wid] = {'job': job, 'tdir': tdir,
                               't0': time.time(),
                               'deadline': time.time() + budget + grace}
            if not pending and not active:
                break
            if pending and not workers and not active:
                if not spawn_one():
                    fatal = True
                    break
            now = time.time()
            if active:
                wait = min(a['deadline'] for a in active.values()) - now
                wait = max(0.0, min(wait, 0.5))
            else:
                wait = 0.2
            try:
                wid, kind, payload = event_q.get(timeout=wait)
            except queue.Empty:
                wid = kind = payload = None
            if kind == 'msg' and wid in workers:
                w = workers[wid]
                msg = payload
                if msg.get('event') == 'ready':
                    w['ready'] = True
                    startup_failures = 0
                elif wid in active:
                    slot = active.pop(wid)
                    _rmtree_scratch(slot['tdir'])
                    emit(slot['job'], msg, slot['t0'])
                    if msg.get('recycle'):
                        workers.pop(wid, None)
                        _stop_inproc_worker(w, force=False)
            elif kind == 'eof':
                w = workers.pop(wid, None)
                if w is not None:
                    slot = active.pop(wid, None)
                    if slot is not None:
                        # Worker crashed mid-task: retry this unit isolated.
                        _rmtree_scratch(slot['tdir'])
                        retry = dict(slot['job'])
                        retry['mode'] = 'subproc'
                        pending.appendleft(retry)
                        _stop_inproc_worker(w, force=True)
                    else:
                        was_ready = w['ready']
                        _stop_inproc_worker(w, force=False)
                        if not was_ready:
                            startup_failures += 1
                            if startup_failures > max(3, target * 2):
                                fatal = True
            now = time.time()
            for wid in list(active):
                if active[wid]['deadline'] <= now:
                    slot = active.pop(wid)
                    w = workers.pop(wid, None)
                    if w is not None:
                        _stop_inproc_worker(w, force=True)
                    _rmtree_scratch(slot['tdir'])
                    job = slot['job']
                    if job['mode'] == 'inproc':
                        # Hung in processor: re-run isolated in a subprocess.
                        retry = dict(job)
                        retry['mode'] = 'subproc'
                        retry['_retries'] = 0
                        pending.appendleft(retry)
                    elif job.get('_retries', 0) < 1:
                        retry = dict(job)
                        retry['mode'] = 'subproc'
                        retry['_retries'] = job.get('_retries', 0) + 1
                        pending.appendleft(retry)
                    else:
                        # Even the isolated retry did not report back in time.
                        emit(job, {'kind': 'timeout'}, slot['t0'])
        if fatal:
            for wid, slot in list(active.items()):
                active.pop(wid, None)
                w = workers.pop(wid, None)
                if w is not None:
                    _stop_inproc_worker(w, force=True)
                _rmtree_scratch(slot['tdir'])
                remaining.append(slot['job']['unit'])
            while pending:
                remaining.append(pending.popleft()['unit'])
        # normal completion: pending and active are empty
    finally:
        for wid, slot in list(active.items()):
            active.pop(wid, None)
            w = workers.pop(wid, None)
            if w is not None:
                _stop_inproc_worker(w, force=True)
            _rmtree_scratch(slot['tdir'])
            if slot['job']['unit'] not in remaining:
                remaining.append(slot['job']['unit'])
        while pending:
            unit = pending.popleft()['unit']
            if unit not in remaining:
                remaining.append(unit)
        for wid, w in list(workers.items()):
            workers.pop(wid, None)
            _stop_inproc_worker(w, force=False)
    return [u for u in remaining if u not in reported]


def _classify_result(name, budget, returncode, stdout, stderr):
    """Map an isolated subprocess exit to the runner's PASS/FAIL/SKIP tuple."""
    if returncode == SKIP_EXIT:
        why = ''
        for line in (stdout or '').splitlines():
            if line.strip().upper().startswith('SKIP:'):
                why = line.strip()
                break
        if why:
            return 'skip', 'SKIP  %s  (%s)' % (name, why)
    if returncode == 0:
        return True, f'PASS  {name}'
    tail = (stdout or '')[-800:] + (stderr or '')[-800:]
    undeclared = ''
    if returncode == SKIP_EXIT:
        undeclared = ('  -- exit 77 with no "SKIP: <reason>" line on '
                      'stdout, so this is a failure, not a self-skip')
    return False, ('FAIL  %s  (exit %s)%s\n%s'
                   % (name, returncode, undeclared, tail))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('filters', nargs='*', help='only run files whose name contains a term')
    ap.add_argument('--fast', action='store_true', help='skip integration (CLI/board) tests')
    ap.add_argument('--timeout', type=float, default=600.0, help='per-test timeout in seconds')
    ap.add_argument('--jobs', '-j', type=int, default=None,
                    help='run this many tests in parallel (default '
                         'min(10, cpu count); 1 = serial)')
    ap.add_argument('--inproc', dest='inproc', action='store_true',
                    default=False, help='run eligible pure unittest.main() '
                    'files in a persistent in-process worker pool, with '
                    'automatic isolated-subprocess fallback (opt-in)')
    ap.add_argument('--no-inproc', dest='inproc', action='store_false',
                    help='disable --inproc (the default isolated-subprocess path)')
    ap.add_argument('--list', action='store_true', help='list tests + classification, run nothing')
    ap.add_argument('--shard', type=_parse_shard, metavar='I/N', default=None,
                    help='run only the I-th of N disjoint slices (0-based), '
                         'for fanning the suite out across machines; see '
                         'tests/stress/modal_suite/run_all_modal.py')
    ap.add_argument('--shard-by', choices=('time', 'stride'), default='time',
                    help='time (default): balance the slices on the measured '
                         'durations in tests/run_all_durations.json (stride '
                         'when there is none); stride: every N-th file by name')
    ap.add_argument('--durations-out', metavar='FILE', default=None,
                    help='also write this run\'s per-test wall seconds (passed '
                         'and timed-out tests) as JSON')
    args = ap.parse_args()

    tests = discover(args.filters)
    if not tests:
        print('No tests matched.')
        return 1

    if args.shard is not None:
        _i, _n = args.shard
        _all = len(tests)
        _table = load_durations() if args.shard_by == 'time' else {}
        tests = shard(tests, _i, _n, _table, fast=args.fast)
        # Announced on its own line so a shard's log says what it covered --
        # an aggregating driver that mis-sharded is otherwise invisible -- and
        # how it was cut: the same index over a different table is a
        # different slice.
        print(f'shard {_i}/{_n}: {len(tests)} of {_all} test file(s), '
              + (f'balanced on {len(_table)} measured durations'
                 if _table else 'strided by name'))
        if not tests:
            # NOT the 'No tests matched' error above: more shards than files
            # is a legitimate fan-out, and this shard passing vacuously is the
            # correct answer. Say it asserted nothing, so nobody reads the
            # green as coverage.
            print('shard is EMPTY (more shards than test files) -- '
                  'nothing to run, asserting nothing')
            print('\n0 passed, 0 failed, 0 timed out, 0 skipped '
                  '(+0 self-skipped) in 0.0s')
            return 0

    if args.list:
        for f in tests:
            kind = 'integration' if is_integration(unit_file(f)) else 'unit'
            print(f'{kind:12s} {unit_name(f)}')
        print(f'\n{len(tests)} tests '
              f'({sum(is_integration(unit_file(f)) for f in tests)} integration).')
        return 0

    passed, failed, skipped = [], [], []
    to_run = []
    for f in tests:
        name = unit_name(f)
        if args.fast and is_integration(unit_file(f)):
            skipped.append(name)
            print(f'SKIP  {name}  (integration; --fast)')
            continue
        to_run.append(f)

    if args.jobs is None:
        jobs = min(10, os.cpu_count() or 4)
    else:
        jobs = args.jobs
    jobs = max(1, jobs)

    # Longest-job-first: use this machine's cache, then the committed
    # durations table, then file size, so known slow tests start first.
    local_timings = load_timings_cache()
    committed_durations = load_durations()
    to_run = ljf_order(to_run, local_timings, committed_durations)

    if jobs > 1 and to_run:
        # Pre-build the shared fixture boards ONCE, serially, before fanning
        # out: fixture_boards.ensure() builds into a shared kicad_files/ path,
        # and two workers racing the same build would collide (the module's
        # own __main__ exists exactly for this pre-build).
        try:
            subprocess.run([sys.executable,
                            os.path.join(TESTS_DIR, 'fixture_boards.py')],
                           cwd=ROOT, capture_output=True, text=True,
                           timeout=args.timeout)
        except subprocess.TimeoutExpired:
            print('WARN  fixture pre-build timed out; continuing')

    # Short names on purpose: Windows paths cap at 260 characters, and tests
    # build deep trees (git object stores, run/board/stage dirs) under TEMP.
    scratch_root = tempfile.mkdtemp(prefix='krt_')

    durations = {}

    def run_one(f):
        name = unit_name(f)
        budget = _declared_budget(unit_file(f), args.timeout)
        tdir = tempfile.mkdtemp(prefix='t', dir=scratch_root)
        env = dict(os.environ, TMPDIR=tdir, TEMP=tdir, TMP=tdir)
        t_start = time.time()
        try:
            result = _run_test(f, name, budget, env)
            # Only a test that ran to the end, or to its budget, says what it
            # COSTS: a failure or a self-skip can stop in a second and would
            # price the test as cheap.
            ok = result[1]
            if ok is True or (isinstance(ok, tuple) and ok and ok[0] == 'timeout'):
                durations[name] = round(time.time() - t_start, 1)
            return result
        finally:
            _rmtree_scratch(tdir)

    def _run_test(f, name, budget, env):
        try:
            # `text=True` alone decodes with the LOCALE default (cp1252 on
            # Windows) and raises UnicodeDecodeError in the reader thread the
            # moment any child prints a byte it cannot decode -- a degree sign,
            # an ohm, a micro. That killed the whole runner mid-suite with a
            # threading traceback and NO summary, which reads as "the tests
            # crashed" rather than "the runner cannot read them". Every other
            # subprocess call in this repo already pins utf-8 + replace.
            r = subprocess.run([sys.executable, '-X', 'utf8', unit_file(f)]
                               + unit_argv(f), cwd=ROOT,
                               capture_output=True, text=True,
                               encoding='utf-8', errors='replace',
                               timeout=budget, env=env)
        except subprocess.TimeoutExpired:
            return name, ('timeout', budget), (f'TIME  {name}  (timeout after '
                                f'{budget:.0f}s -- NOT a failed '
                                f'assertion; re-run it alone before treating '
                                f'it as one)')
        if r.returncode == SKIP_EXIT:
            # A test that cannot run (a fixture or dependency it needs is
            # absent) must not report PASS. Before this existed, `sys.exit(0)`
            # after printing "SKIP: ..." was indistinguishable from a green
            # run -- which is how the placement branch's headline acceptance
            # test reported PASS on every clone while asserting nothing.
            #
            # THE REASON LINE IS THE EVIDENCE, not decoration. 77 is an
            # ordinary exit code for a crash or a propagated child status, and
            # a bucket that trusts the NUMBER alone turns any such failure
            # into a green suite -- strictly worse than the `FAIL (exit 77)`
            # it replaced. A declared skip SAYS so on stdout; anything else
            # falls through to FAIL below.
            # `SKIP:` WITH THE COLON. Bare `SKIP` matches ordinary prose --
            # this repo's tools print lines like
            # "skipping d... (already routed)" -- so a genuine crash that
            # exited 77 while being chatty was re-bucketed as a skip and the
            # suite went green. All four self-skipping tests on main print
            # the colon form.
            why = ''
            for line in (r.stdout or '').splitlines():
                if line.strip().upper().startswith('SKIP:'):
                    why = line.strip()
                    break
            if why:
                return name, 'skip', 'SKIP  %s  (%s)' % (name, why)
        if r.returncode == 0:
            return name, True, f'PASS  {name}'
        tail = (r.stdout or '')[-800:] + (r.stderr or '')[-800:]
        undeclared = ''
        if r.returncode == SKIP_EXIT:
            undeclared = ('  -- exit 77 with no "SKIP: <reason>" line on '
                          'stdout, so this is a failure, not a self-skip')
        return name, False, ('FAIL  %s  (exit %s)%s\n%s'
                             % (name, r.returncode, undeclared, tail))

    timed_out = []
    self_skipped = []

    def record(name, ok, line):
        if ok == 'skip':
            # NOT a pass and NOT a timeout: the test declined to run. Kept in
            # its own bucket so the summary cannot read as green.
            self_skipped.append(name)
        elif isinstance(ok, tuple) and ok and ok[0] == 'timeout':
            # Carry the budget this test ACTUALLY got. The summary used to
            # print the global --timeout for every row, so a test killed at
            # its own declared 1800s was reported as "Timed out at 600s" --
            # which sends the reader to raise a cap the test had already been
            # given 3x of. The per-test TIME line was right all along; only
            # the line people read was wrong.
            timed_out.append((name, ok[1]))
        elif ok:
            passed.append(name)
        else:
            failed.append(name)
        print(line)

    t0 = time.time()
    try:
        remaining = to_run
        if args.inproc and to_run:
            def report(unit, name, budget, ok, line, elapsed):
                if ok is True or (isinstance(ok, tuple) and ok and ok[0] == 'timeout'):
                    durations[name] = round(elapsed, 1)
                record(name, ok, line)
            remaining = run_inproc_pool(to_run, jobs, scratch_root,
                                        args.timeout, report)
        if remaining:
            if jobs == 1:
                for f in remaining:
                    record(*run_one(f))
            else:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=jobs) as ex:
                    for name, ok, line in ex.map(run_one, remaining):
                        record(name, ok, line)
    finally:
        _rmtree_scratch(scratch_root)
        save_timings_cache(durations)

    dt = time.time() - t0
    # A TIMEOUT AND A FAILED ASSERTION ARE DIFFERENT FACTS: a timeout moving
    # in or out of the list is a machine-speed fact, not a code fact, so it
    # gets its own bucket and never joins the exit-deciding `failed` count on
    # its own -- but the exit code still goes non-zero, because an unfinished
    # suite is not a green one.
    if self_skipped:
        print(f'\nSELF-SKIPPED ({len(self_skipped)}) -- these asserted '
              f'NOTHING; they are not passes:')
        for n in self_skipped:
            print(f'  {n}')
    print(f'\n{len(passed)} passed, {len(failed)} failed, '
          f'{len(timed_out)} timed out, {len(skipped)} skipped '
          f'(+{len(self_skipped)} self-skipped) in {dt:.1f}s')
    if failed:
        print('Failed: ' + ', '.join(failed))
    if timed_out:
        print('Timed out: ' + ', '.join(
            f'{n} (at its own {b:.0f}s budget)' if b > args.timeout
            else f'{n} (at {b:.0f}s)' for n, b in timed_out))
        print('  A timeout is not evidence of a broken test. Re-run each one '
              'alone (or raise --timeout) before recording it as a failure.')
    # Per-test wall seconds, for balancing shards: one line, after the
    # summary, on a SHARD's run only (run_all_modal.py always passes --shard
    # and collects it); a full local run would print ~30 KB of it.
    if args.shard is not None:
        print('DURATIONS: ' + json.dumps(dict(sorted(durations.items()))))
    if args.durations_out:
        with open(args.durations_out, 'w', encoding='utf-8') as f:
            json.dump(dict(sorted(durations.items())), f, indent=0)
    return 1 if (failed or timed_out) else 0


def _rmtree_scratch(path, waits=(0.25, 0.5, 1.0, 2.0)):
    """Remove a test's scratch dir, read-only files included.

    Git writes its object files read-only, and on Windows rmtree cannot unlink
    one, so a plain rmtree(ignore_errors=True) silently keeps any test's git
    fixture. Clear the bit and retry.

    A file still OPEN cannot be removed on Windows either, and a test's child
    can hold one for a moment after the test itself has exited -- measured: a
    run left two scratch dirs behind, one holding KiCad's single-instance lock
    (org.kicad.kicad/instances) from a kicad-cli it spawned, and a rerun of the
    same tests left none. So a dir that survives the first pass is retried
    after short waits (3.75 s in all, and only then). Anything still held after
    that (a child a timeout orphaned) is NAMED, never hidden.
    """
    def _writable_retry(func, p, _exc):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except OSError:
            pass
    handler = ({'onexc': _writable_retry} if sys.version_info >= (3, 12)
               else {'onerror': _writable_retry})
    shutil.rmtree(path, **handler)
    for wait in waits:
        if not os.path.exists(path):
            return
        time.sleep(wait)
        shutil.rmtree(path, **handler)
    if os.path.exists(path):
        print(f'WARN  could not fully remove scratch dir {path}')


if __name__ == '__main__':
    if len(sys.argv) >= 2 and sys.argv[1] == _INPROC_WORKER_FLAG:
        sys.exit(_inproc_worker_main(sys.argv[2:]))
    sys.exit(main())
