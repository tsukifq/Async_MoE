"""Keep the full audit history while exposing only the active scope to a service."""
import json
from pathlib import Path
import threading
import time

from benchmarks.prefill_e2e.ca_cell_audit import clean, window


def audit_type(ProcessAudit):
    class ScopedAudit(ProcessAudit):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.guard_lock = threading.RLock()
            self.history = []
            self.scope_start = None
            self.scope_kind = 'idle'
            self.scope_bad = False
            outer = self
            class View:
                @property
                def bad(self):
                    with outer.guard_lock:
                        return outer.scope_bad
            self.view = View()

        def sample(self):
            with self.guard_lock:
                super().sample()
                with self.path.open('rb') as stream:
                    stream.seek(max(0, self.path.stat().st_size - 256*1024))
                    row = json.loads(stream.read().splitlines()[-1])
                self.history.append(row)
                if self.scope_start is not None:
                    self.scope_bad |= not clean(row)

        def begin(self, begin, kind):
            with self.guard_lock:
                self.scope_start, self.scope_kind = begin, kind
                self.scope_bad = not window(self.history, begin, self.history[-1]['time'])['valid']

        def idle_scope(self):
            with self.guard_lock:
                self.scope_start, self.scope_kind, self.scope_bad = None, 'idle', False

        def receipt(self, end):
            # Obtain the closing bracket after metrics were written.
            while True:
                with self.guard_lock:
                    if self.history[-1]['time'] >= end:
                        return window(list(self.history), self.scope_start, end, source=self.path)
                time.sleep(.1)

        def quiet30(self, service, path, abort):
            self.idle_scope()
            since = None
            path = Path(path)
            with path.open('a') as out:
                while True:
                    if abort():
                        raise RuntimeError('owner stop while awaiting quiet30')
                    with self.guard_lock:
                        row = dict(self.history[-1])
                        recent = [r for r in self.history if since is not None and r['time'] >= since]
                    # Allocated memory belonging to this live service is allowed.
                    # All8 must have zero GPU utilization and no running/queued request.
                    loads = service.loads().get('loads', [])
                    quiet = (time.time()-row['time'] < 30 and clean(row)
                        and all(c['utilization'] == 0 for c in row['cards'])
                        and all(clean(r) and all(c['utilization']==0 for c in r['cards']) for r in recent)
                        and len(loads) == 8 and {r['dp_rank'] for r in loads} == set(range(8))
                        and all(r.get('num_running_reqs',0)==0 and r.get('num_waiting_reqs',0)==0 for r in loads))
                    now = row['time']
                    since = (now if since is None else since) if quiet else None
                    elapsed = now-since if since is not None else 0
                    out.write(json.dumps(dict(time=time.time(), audit_time=now, quiet=quiet,
                        uninterrupted_seconds=elapsed, own_service_memory_allowed=True))+'\n')
                    out.flush()
                    if elapsed >= 30:
                        # Begin at an actually observed clean sample, at least30s
                        # before any flush/gateway work. Not a replay-only window.
                        self.begin(since, 'cell')
                        return since
                    time.sleep(1)
    return ScopedAudit
