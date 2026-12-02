"""The activity marker an on-demand instance's idle timer watches."""

from pathlib import Path


def touch_activity_marker(path: str | None) -> None:
    """Set the marker's modification time to now (no-op when `path` is None).

    The idle timer on the instance stops it once the marker is older than its idle
    limit, so every chat start, resume and message calls this.
    """
    if not path:
        return
    marker = Path(path)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
