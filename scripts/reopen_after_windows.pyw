"""Wait for existing Studio windows to exit before opening the updated camera."""
from airdraw.paths import PROJECT_ROOT
import ctypes
from ctypes import wintypes
from pathlib import Path
import subprocess
import sys
import time

root = PROJECT_ROOT
kernel = ctypes.WinDLL('kernel32', use_last_error=True)
kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
kernel.OpenProcess.restype = wintypes.HANDLE
kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
kernel.WaitForSingleObject.restype = wintypes.DWORD
kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
handles = [kernel.OpenProcess(0x00100000, False, int(pid)) for pid in sys.argv[1:]]
try:
    deadline = time.monotonic() + 1800
    while any(h and kernel.WaitForSingleObject(h, 0) == 258 for h in handles):
        if time.monotonic() >= deadline:
            sys.exit(1)
        time.sleep(1)
    subprocess.Popen([str(root/'venv/Scripts/pythonw.exe'), str(root/'launch_studio.pyw'), '--camera'],
                     cwd=root)
finally:
    for handle in handles:
        if handle:
            kernel.CloseHandle(handle)
