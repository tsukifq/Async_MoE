"""Record clock facilities without assuming CONFIG_TIME_NS/proc exposure."""
import os
from pathlib import Path
import time


def identity():
    def text(path):
        try:return Path(path).read_text()
        except OSError:return None
    try:namespace=os.readlink('/proc/self/ns/time')
    except OSError:namespace=None
    return dict(time_namespace=namespace,timens_offsets=text('/proc/self/timens_offsets'),
        boot_id=text('/proc/sys/kernel/random/boot_id'),kernel=os.uname().release,
        monotonic_implementation=time.get_clock_info('monotonic').implementation)
