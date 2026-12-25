"""Run a Python module or script with TCP/IP networking disabled."""
import os
from pathlib import Path
import runpy
import socket
import sys


def block(*args, **kwargs):
    raise RuntimeError("Network access is disabled for EXP006A encoding and replay")


def main():
    for attr in ("connect", "connect_ex", "sendto", "sendmsg"):
        original = getattr(socket.socket, attr)

        def local_only(sock, *args, original=original, **kwargs):
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                block()
            return original(sock, *args, **kwargs)

        setattr(socket.socket, attr, local_only)
    for attr in ("create_connection", "getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr"):
        setattr(socket, attr, block)
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[name] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.argv.pop(0)
    if sys.argv[0] == "-m":
        sys.argv.pop(0)
        runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
    else:
        sys.path.insert(0, str(Path(sys.argv[0]).resolve().parent))
        runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
