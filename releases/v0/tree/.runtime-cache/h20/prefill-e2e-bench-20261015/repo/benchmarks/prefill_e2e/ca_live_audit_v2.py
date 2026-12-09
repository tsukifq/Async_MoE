"""Sample NVML outside the short lock read by the request dispatcher."""
import json
import threading

from benchmarks.prefill_e2e.ca_cell_audit import clean
from benchmarks.prefill_e2e.ca_live_audit import audit_type as original_audit_type


def audit_type(ProcessAudit):
    Base = original_audit_type(ProcessAudit)
    class NonBlockingAudit(Base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.sample_serial_lock = threading.Lock()

        def sample(self):
            # NVML/docker queries can take seconds. The dispatcher's view.bad
            # only reads scope state, and must never wait for these queries.
            with self.sample_serial_lock:
                ProcessAudit.sample(self)
                with self.path.open('rb') as stream:
                    stream.seek(max(0, self.path.stat().st_size-256*1024))
                    row = json.loads(stream.read().splitlines()[-1])
                with self.guard_lock:
                    self.history.append(row)
                    if self.scope_start is not None:
                        self.scope_bad |= not clean(row)
    return NonBlockingAudit
