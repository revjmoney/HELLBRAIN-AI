"""Balance Windows timer requests used by synchronous Doom IPC waits."""
import ctypes
import sys


class WindowsTimer:
    def __init__(self, milliseconds=1):
        self._resolution = 0
        self._api = None
        if sys.platform == "win32" and milliseconds:
            self._api = ctypes.WinDLL("winmm")
            for name in ("timeBeginPeriod", "timeEndPeriod"):
                function = getattr(self._api, name)
                function.argtypes = [ctypes.c_uint]
                function.restype = ctypes.c_uint
            if self._api.timeBeginPeriod(milliseconds) == 0:
                self._resolution = milliseconds

    def close(self):
        if self._resolution:
            self._api.timeEndPeriod(self._resolution)
            self._resolution = 0
