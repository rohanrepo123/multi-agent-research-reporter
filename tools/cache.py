"""Small bounded in-process TTL cache for repeat research requests."""
from collections import OrderedDict
from copy import deepcopy
import threading
import time


class TTLCache:
    def __init__(self, ttl_seconds=0, max_entries=128, clock=time.monotonic):
        self.ttl_seconds = max(0, ttl_seconds)
        self.max_entries = max(1, max_entries)
        self.clock = clock
        self._entries = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        if self.ttl_seconds == 0:
            return None
        now = self.clock()
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                return None
            expires, value = item
            if expires <= now:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return deepcopy(value)

    def set(self, key, value):
        if self.ttl_seconds == 0:
            return
        with self._lock:
            self._entries[key] = (self.clock() + self.ttl_seconds, deepcopy(value))
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
