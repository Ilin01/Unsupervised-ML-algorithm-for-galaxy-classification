"""
Optional memory logging for ``run_classify(measure_ram=True)``.

Only imported when ``measure_ram`` is True. Reads /proc and /sys (Linux), so it
needs no extra packages; anything unreadable is shown as ``n/a``.

How it works
------------
``run_classify`` wraps the run in ``with MemoryMonitor(...)`` and calls
``begin(stage)`` / ``end()`` around every stage (``log(label)`` after every
prediction batch). A daemon thread samples every ``interval`` seconds:

* main process: current RSS, plus the kernel's own peak (VmHWM), which also
  catches spikes between two samples; the peak is reset at each stage start;
* worker processes (all descendants, e.g. multiprocessing.Pool workers): RSS
  and PSS (PSS divides shared pages between the processes that share them);
* the Slurm cgroup: memory used, and its limit if one is set.

Each stage keeps its own peak values; ``summary()`` prints them as a table.

Terms: RSS = resident memory of a process; PSS = proportional set size;
cgroup = the kernel memory accounting group Slurm puts the job in.
"""
import os
import resource
import threading

GIB = 1024 ** 3
PAGE = os.sysconf('SC_PAGE_SIZE')


def _read(path):
    """Text of a small /proc or /sys file, or None (e.g. the process ended)."""
    try:
        with open(path) as f:
            return f.read()
    except (OSError, UnicodeDecodeError):
        return None


def _kib_fields(text, *names):
    """Values in bytes of ``Name:   123 kB`` lines (None where missing)."""
    found = {}
    for line in (text or '').splitlines():
        key, _, rest = line.partition(':')
        if key in names:
            found[key] = int(rest.split()[0]) * 1024
    return [found.get(n) for n in names]


def _int_file(path):
    """Integer content of a /sys file, or None."""
    try:
        return int(_read(path))
    except (TypeError, ValueError):  # missing file, or "max"
        return None


def _children_from_task(pid):
    """Direct children from /proc/<pid>/task/*/children, or None if unsupported."""
    try:
        tids = os.listdir(f'/proc/{pid}/task')
    except OSError:
        return []  # process ended
    if not os.path.exists(f'/proc/self/task/{os.getpid()}/children'):
        return None
    kids = []
    for tid in tids:
        kids += [int(p) for p in (_read(f'/proc/{pid}/task/{tid}/children') or '').split()]
    return kids


def _children_from_scan():
    """Map parent PID -> child PIDs by scanning /proc/[0-9]*/stat."""
    tree = {}
    for name in os.listdir('/proc'):
        if name.isdigit():
            stat = _read(f'/proc/{name}/stat')
            if stat:
                # The command name may contain spaces, so split after the last ')'.
                tree.setdefault(int(stat.rpartition(')')[2].split()[1]), []).append(int(name))
    return tree


def _descendants(root):
    """PIDs of all live child/worker processes of ``root``, at any depth."""
    tree = _children_from_scan() if _children_from_task(root) is None else None
    seen, todo = set(), [root]
    while todo:
        pid = todo.pop()
        kids = tree.get(pid, []) if tree is not None else (_children_from_task(pid) or [])
        new = [k for k in kids if k not in seen]
        seen.update(new)
        todo += new
    return seen


def _find_cgroup():
    """(version, directory, limit) of the tightest memory cgroup of this process.

    Slurm may set the limit on a parent (job or step) directory, so parents are
    searched too. Without any limit, this process's own cgroup is used.
    """
    for line in (_read('/proc/self/cgroup') or '').splitlines():
        _, controllers, path = line.split(':', 2)
        if controllers == '':
            version, base = 2, '/sys/fs/cgroup'
            usage, cap = 'memory.current', 'memory.max'
        elif 'memory' in controllers.split(','):
            version, base = 1, '/sys/fs/cgroup/memory'
            usage, cap = 'memory.usage_in_bytes', 'memory.limit_in_bytes'
        else:
            continue
        own = best = None
        d = os.path.normpath(base + path)
        while d.startswith(base):
            if os.path.exists(os.path.join(d, usage)):
                limit = _int_file(os.path.join(d, cap))
                if limit is not None and limit >= 1 << 60:  # v1 "unlimited"
                    limit = None
                own = own or (version, d, None)
                if limit is not None and (best is None or limit < best[2]):
                    best = (version, d, limit)
            d = os.path.dirname(d)
        if best or own:
            return best or own
    return None


def _cgroup_memory(cgroup):
    """(usage, reclaimable page cache) in bytes; None where unreadable."""
    if cgroup is None:
        return None, None
    version, d, _ = cgroup
    usage = _int_file(os.path.join(d, 'memory.current' if version == 2 else 'memory.usage_in_bytes'))
    key = 'inactive_file' if version == 2 else 'total_inactive_file'
    cache = None
    for line in (_read(os.path.join(d, 'memory.stat')) or '').splitlines():
        name, _, value = line.partition(' ')
        if name == key:
            cache = int(value)
    return usage, cache


def _g(value):
    """Bytes as a GiB string, 'n/a' for None."""
    return f'{value / GIB:.2f}' if value is not None else 'n/a'


def _larger(a, b):
    """max(a, b) where None means 'unknown'."""
    return b if a is None else a if b is None else max(a, b)


class MemoryMonitor:
    """Sample memory in a background thread; use as a context manager.

    The thread never prints, so a worker forked while it runs cannot inherit a
    locked output stream. All printing happens in the main thread.
    """

    def __init__(self, run_number, interval=0.5):
        self.run_number = run_number
        self.interval = interval
        self.pid = os.getpid()
        self.cgroup = _find_cgroup()
        self.stages = []       # (name, peak total, peak PSS, peak main, peak cgroup)
        self.job_total = 0     # highest parent + workers RSS
        self.job_pss = 0
        self.job_cgroup = None
        self.main_peak = 0     # highest main-process RSS
        self.stage = None
        self.lock = threading.Lock()
        self.stop = threading.Event()

    # --- measuring --------------------------------------------------------
    def _main(self):
        """(current RSS, kernel peak RSS since the last reset) of this process."""
        rss, hwm = _kib_fields(_read('/proc/self/status'), 'VmRSS', 'VmHWM')
        if hwm is None:
            hwm = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        return rss or 0, max(hwm, rss or 0)

    def _reset_hwm(self):
        """Restart the kernel's peak counter for this process. The reset also
        restarts ru_maxrss, so the whole-run peak is kept in ``main_peak``."""
        try:
            with open('/proc/self/clear_refs', 'w') as f:
                f.write('5')
            return True
        except OSError:
            return False

    def _sample(self):
        """Take one measurement and raise the stage and job peaks if needed."""
        with self.lock:
            rss, hwm = self._main()
            total, pss = rss, rss
            workers = _descendants(self.pid)
            if workers:
                for pid in workers:
                    total += _kib_fields(_read(f'/proc/{pid}/status'), 'VmRSS')[0] or 0
                # RSS counts pages shared by forked workers once per process;
                # PSS splits them, so its sum is the real use. It is slower to
                # read, so it is only taken while workers exist.
                parts = [_kib_fields(_read(f'/proc/{p}/smaps_rollup'), 'Pss')[0]
                         for p in (self.pid, *workers)]
                pss = None if parts[0] is None else sum(p or 0 for p in parts)
            usage, _ = _cgroup_memory(self.cgroup)

            # Before the first reset works, VmHWM includes earlier stages, so
            # it only says something about this stage if it has grown.
            main = hwm if self.hwm_is_stage or hwm > self.hwm_at_start else rss
            self.now_total, self.now_main = total, rss
            self.s_main = max(self.s_main, main)
            # The kernel peak also catches main-process spikes between samples.
            self.s_total = max(self.s_total, total, main)
            if pss is not None:
                self.s_pss = max(self.s_pss, pss, main)
            self.s_cgroup = _larger(self.s_cgroup, usage)

            self.main_peak = max(self.main_peak, hwm)
            self.job_total = max(self.job_total, self.s_total, self.main_peak)
            self.job_pss = max(self.job_pss, self.s_pss, self.main_peak)
            self.job_cgroup = _larger(self.job_cgroup, usage)

    def _loop(self):
        """Background thread: sample until stop is set."""
        while not self.stop.wait(self.interval):
            try:
                self._sample()
            except Exception:
                pass  # memory logging must never break a run

    def begin(self, name):
        """Start a new stage: clears all per-stage peaks."""
        with self.lock:
            _, hwm = self._main()
            self.main_peak = max(self.main_peak, hwm)
            self.hwm_is_stage = self._reset_hwm()
            self.hwm_at_start = hwm
            self.s_total = self.s_pss = self.s_main = 0
            self.s_cgroup = None
            self.stage = name
        self._sample()

    # --- reporting --------------------------------------------------------
    def log(self, label):
        """Print one memory line for the current stage (e.g. after a batch)."""
        self._sample()
        usage, cache = _cgroup_memory(self.cgroup)
        free = None
        if self.cgroup and self.cgroup[2] is not None and usage is not None:
            # Page cache the kernel can drop still counts as available.
            free = min(self.cgroup[2], self.cgroup[2] - usage + (cache or 0))
        node = _kib_fields(_read('/proc/meminfo'), 'MemAvailable')[0]
        if self.cgroup is not None and self.cgroup[2] is None:
            limit = 'no limit'
        else:
            limit = _g(free)
        print(f"model {self.run_number}: RAM [{label}] GiB: "
              f"now {_g(self.now_total)} (main {_g(self.now_main)}) | "
              f"stage peak {_g(self.s_total)} | process peak {_g(self.main_peak)} | "
              f"cgroup used {_g(usage)}, free {limit} | node free {_g(node)}", flush=True)

    def end(self):
        """Finish the current stage: print its line and store its peaks."""
        self.log(self.stage)
        self.stages.append((self.stage, self.s_total, self.s_pss, self.s_main, self.s_cgroup))
        self.stage = None

    def summary(self):
        """Print the memory table."""
        def row(name, *values):
            cells = ''.join(f"{f'{v / GIB:.2f} ({v / 1e9:.2f})' if v is not None else 'n/a':>19}" for v in values)
            print(f"  {name:<42}{cells}")

        print(f"\n{'=' * 120}")
        print(f"model {self.run_number}: MEMORY SUMMARY   peak values in GiB (GB)")
        print(f"{'=' * 120}")
        print(f"  {'Stage':<42}{'Total RSS':>19}{'Total PSS':>19}{'Main RSS':>19}{'Cgroup use':>19}")
        for name, *values in self.stages:
            row(name, *values)
        print('-' * 120)
        row('OVERALL JOB PEAK', self.job_total, self.job_pss, self.main_peak, self.job_cgroup)
        print('=' * 120)
        limit = self.cgroup[2] if self.cgroup else None
        print(f"  Total = main process + workers. RSS counts shared pages once per process; PSS counts them once.\n"
              f"  Cgroup use includes file cache and anything else in the cgroup (limit: "
              f"{_g(limit) + ' GiB' if limit is not None else 'none found'}).\n"
              f"  Workers are sampled every {self.interval} s, so shorter worker spikes can be missed.\n"
              f"  Also check sacct MaxRSS for the full job/step.\n", flush=True)

    # --- start / stop -----------------------------------------------------
    def __enter__(self):
        self.begin('start-up')
        self.thread = threading.Thread(target=self._loop, name='memory-monitor', daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            # If the run failed, still report how far it got.
            if exc_type is not None and self.stage is not None:
                self.end()
                self.summary()
        except Exception:
            pass  # never hide the real error
        finally:
            self.stop.set()
            self.thread.join()
        return False
