"""Where the vision nodes write, per run (21 Nov V50 / V52). No ROS, so it is testable anywhere.

start_run.sh gives scene_node, cv_findings and task_reporter the run name (-p run:=V53), and each
writes under its own name:
  ~/scene_log_<RUN>/            scene_node's photos + answers (cv_findings' photo paths)
  ~/findings_<RUN>.csv          cv_findings: every finding so far, rewritten on each one
  ~/task_reports_<RUN>.jsonl    task_reporter: every payload sent (or logged, in a dry run)
  ~/vlm_queries_<RUN>.jsonl     scene_node: every trigger, photo and VLM query attempt (23 Nov)
fetch.sh (laptop) copies and deletes only these (and the bt_runner CSV its bt_<RUN>.log names).

V50: the last run's fetch deleted the shared ~/scene_log while V50 started; every photo save failed.
V52: ~/task_reports.jsonl still held V50's report; V52's findings folder got V50's and V51's CSVs.

Without a run name (vision.launch.py, a node started by hand) the old names: ~/scene_log,
~/task_reports.jsonl; cv_findings' CSV then gets the start time, ~/findings_cvf_<date>_<time>.csv.
An explicit path parameter (save_dir, photo_dir, findings_csv, out_file) always wins.
"""
import csv
import io
import json
import os
import re
import threading
import time

RUN_RE = re.compile(r'^[A-Za-z0-9_]+$')          # as start_run.sh / fetch.sh
CSV_FIELDS = ('id', 'kind', 'label', 'x', 'y', 'position_known', 'sigma', 'confidence', 'reports',
              'source', 'photo', 'evidence')     # the columns of bt_runner's ReportFindings CSV


def run_name(run):
    """The run name, '' for none; ValueError for one fetch.sh could not name (not letters, digits, _)."""
    run = str(run or '').strip()
    if run and not RUN_RE.match(run):
        raise ValueError(f'run name {run!r}: letters, digits and _ only')
    return run


def _home(name):
    return os.path.join(os.path.expanduser('~'), name)


def scene_dir(run='', explicit=''):
    """scene_node's save_dir (and cv_findings' photo_dir)."""
    if explicit:
        return os.path.expanduser(explicit)
    run = run_name(run)
    return _home(f'scene_log_{run}' if run else 'scene_log')


def task_reports(run='', explicit=''):
    """task_reporter's out_file."""
    if explicit:
        return os.path.expanduser(explicit)
    run = run_name(run)
    return _home(f'task_reports_{run}.jsonl' if run else 'task_reports.jsonl')


def vlm_log(run='', explicit=''):
    """scene_node's query log (JsonlLog): every trigger, photo, VLM send and its outcome (23 Nov)."""
    if explicit:
        return os.path.expanduser(explicit)
    run = run_name(run)
    return _home(f'vlm_queries_{run}.jsonl' if run else 'vlm_queries.jsonl')


class JsonlLog:
    """An append-only JSON-lines log, one record per write: {"t": unix time, "kind": ..., ...}.
    Thread-safe; never raises (a full disk or a bad path must not stop the vision): a failed write
    returns False and keeps the error in .error. Each line is flushed, so a Ctrl-C loses nothing."""

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.error = None
        self.n = 0

    def write(self, kind, **fields):
        rec = {'t': round(time.time(), 3), 'kind': str(kind)}
        rec.update(fields)
        try:
            line = json.dumps(rec, default=str)
            with self.lock:
                with open(self.path, 'a') as f:
                    f.write(line + '\n')
                self.n += 1
            return True
        except (OSError, TypeError, ValueError) as e:
            self.error = f'{type(e).__name__}: {e}'
            return False


def findings_csv(run='', explicit='', now=None):
    """cv_findings' CSV."""
    if explicit:
        return os.path.expanduser(explicit)
    run = run_name(run)
    if run:
        return _home(f'findings_{run}.csv')
    stamp = time.strftime('%Y%m%d_%H%M%S', time.localtime(time.time() if now is None else now))
    return _home(f'findings_cvf_{stamp}.csv')


def write_atomic(path, text):
    """Write text to path all at once: a temporary file beside it, flushed, then renamed over it. A
    Ctrl-C or a kill at any moment leaves the old file or the new one, never half of one."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, f'.{os.path.basename(path)}.{os.getpid()}.tmp')
    try:
        with open(tmp, 'w', newline='') as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def findings_table(best, reports):
    """CSV text of the findings: best {id: the most confident finding dict}, reports {id: how many
    times reported}. One row per id, sorted, bt_runner's columns."""
    out = io.StringIO()
    w = csv.writer(out, lineterminator='\n')
    w.writerow(CSV_FIELDS)
    for k in sorted(best):
        d = best[k]
        w.writerow([k, d.get('kind', ''), d.get('label', ''), f"{float(d.get('x', 0.0)):.3f}",
                    f"{float(d.get('y', 0.0)):.3f}", 1 if d.get('position_known') else 0,
                    f"{float(d.get('position_sigma', 0.0)):.3f}", f"{float(d.get('confidence', 0.0)):.3f}",
                    int(reports.get(k, 1)), d.get('source', ''), d.get('photo', ''),
                    str(d.get('evidence', '')).replace('\n', ' ').replace('\r', ' ')])
    return out.getvalue()


class FindingsCsv:
    """Every finding so far in one CSV, rewritten (write_atomic) on each new one. V52: the only CSV
    was bt_runner's, written when the tree ends; the stop ended the tree first and there was none."""

    def __init__(self, path):
        self.path = path
        self.best, self.reports = {}, {}

    def add(self, d):
        """A finding dict (findings.make_finding); the file is written before this returns."""
        k = d['id']
        self.reports[k] = self.reports.get(k, 0) + 1
        old = self.best.get(k)
        if old is None or (d['confidence'], d['stamp']) >= (old['confidence'], old['stamp']):
            self.best[k] = d
        self.write()

    def write(self):
        write_atomic(self.path, findings_table(self.best, self.reports))
