"""Classify abort/drain failures as an owned service lifecycle transition."""
import http.client
import json
import subprocess
import urllib.error


class ServiceNeedsRestart(RuntimeError):
    pass


def service_unavailable(error):
    text = repr(error).lower()
    if any(marker in text for marker in (
            'sources changed', 'source verification mismatch', 'refusing to stop',
            'numerical', 'tensor proof', 'cold treatment')):
        return False
    if isinstance(error, (json.JSONDecodeError, urllib.error.URLError,
                          OSError, TimeoutError, http.client.HTTPException)):
        return True
    # StageService.stop aggregates lifecycle failures in a RuntimeError.
    if isinstance(error, subprocess.CalledProcessError):
        text += ' ' + str(error.stderr).lower() + ' ' + str(error.stdout).lower()
    if 'calledprocesserror' in text and 'docker' in text and ('inspect' in text or 'exec' in text):
        return True
    return any(marker in text for marker in (
        'jsondecodeerror', 'connection refused', 'connection reset',
        'remote end closed', 'no such container', 'no such object',
        'is not running', 'server exited', 'service already stopped'))


def recover_requests(abort_request, drain):
    """Never let an empty abort response terminate the whole experiment."""
    try:
        response = abort_request()
        if response is None or response == '' or response == b'':
            return dict(restart_required=True, reason='empty abort response', stage='abort')
    except Exception as error:
        if not service_unavailable(error):
            raise
        return dict(restart_required=True, reason=repr(error), stage='abort')
    try:
        drain()
    except Exception as error:
        if not service_unavailable(error):
            raise
        return dict(restart_required=True, reason=repr(error), stage='drain')
    return dict(restart_required=False, reason='abort and drain completed', stage='ready')
