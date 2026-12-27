"""Saved poses / camera / body settings, stored as one small JSON file.

Lives outside the plugin so it survives reinstalls, like Krita's own presets.
"""
import json
import os


def store_dir():
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(
        os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "krita", "figure_pose")


def store_path():
    return os.path.join(store_dir(), "poses.json")


class PresetStore(object):
    """Tiny JSON-backed store: {name: {"pose":…, "camera":…, "body":…}}."""

    def __init__(self, path=None):
        self.path = path or store_path()
        self._data = None

    # ------------------------------------------------------------------
    def _load(self):
        if self._data is None:
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, dict):
                    data = {}
            except Exception:
                data = {}
            data.setdefault("poses", {})
            data.setdefault("last_model", "")
            self._data = data
        return self._data

    def _flush(self):
        data = self._load()
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, sort_keys=True)
            os.replace(tmp, self.path)
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------
    def names(self):
        return sorted(self._load()["poses"].keys())

    def get(self, name):
        return self._load()["poses"].get(name)

    def put(self, name, payload):
        self._load()["poses"][name] = payload
        return self._flush()

    def remove(self, name):
        poses = self._load()["poses"]
        if name in poses:
            del poses[name]
            return self._flush()
        return False

    # ------------------------------------------------------------------
    def last_model(self):
        return self._load().get("last_model", "")

    def set_last_model(self, path):
        self._load()["last_model"] = path or ""
        self._flush()

    # ------------------------------------------------------------------
    # the figures you actually open, so they stay one click away
    # ------------------------------------------------------------------
    def recents(self, limit=8):
        out = [p for p in self._load().get("recents", []) if isinstance(p, str)]
        return out[:limit]

    def add_recent(self, path, limit=8):
        """Put *path* first in the recent list (no duplicates, newest first)."""
        path = path or ""
        data = self._load()
        items = [p for p in data.get("recents", []) if p and p != path]
        if path:
            items.insert(0, path)
        data["recents"] = items[:limit]
        return self._flush()
