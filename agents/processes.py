"""Small OS-only helpers for cleaning up owned child processes."""

import os
import signal
import subprocess


def descendant_pids(pid):
    """Snapshot Linux descendants, children last; never include peer processes."""
    descendants = []
    try:
        with open(f"/proc/{pid}/task/{pid}/children") as handle:
            children = [int(value) for value in handle.read().split()]
        for child in children:
            descendants.extend(descendant_pids(child))
            descendants.append(child)
    except (OSError, ValueError):
        pass
    return descendants


def stop_process_tree(proc):
    """Stop/reap a Popen child launched with start_new_session=True.

    Snapshot before stopping the leader: shell tools may own separate sessions,
    and would otherwise be reparented before we could find them on Linux.
    """
    descendants = descendant_pids(proc.pid)

    def send(sig):
        for pid in descendants:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass

    try:
        send(signal.SIGTERM)
        proc.wait(timeout=0.3)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        pass
    finally:
        # The leader may have exited while descendants still own output pipes.
        send(signal.SIGKILL)
        try:
            proc.wait(timeout=0.3)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            pass
