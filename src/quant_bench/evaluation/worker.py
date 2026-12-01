"""Standalone isolated Python execution target. Never import candidate code in host."""
import ctypes
import json
import math
import resource
import sys


def lock_down():
    resource.setrlimit(resource.RLIMIT_AS, (256 << 20, 256 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (8, 9))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    ctx = lib.seccomp_init(0x80000000)  # SCMP_ACT_KILL_PROCESS
    if not ctx:
        raise RuntimeError("seccomp init failed")
    for name in ("read","write","brk","mmap","munmap","mremap","mprotect","futex","clock_gettime",
                 "rt_sigreturn","exit","exit_group","close","getpid"):
        number = lib.seccomp_syscall_resolve_name(name.encode())
        if number >= 0 and lib.seccomp_rule_add(ctx, 0x7fff0000, number, 0):
            raise RuntimeError("seccomp setup failed")
    if lib.seccomp_load(ctx):
        raise RuntimeError("seccomp load failed")


if __name__ == "__main__":
    lock_down()
    print("READY", flush=True)
    scope = {"math": math}
    for line in sys.stdin.buffer:
        try:
            name, args = json.loads(line)
            if name == "load":
                exec(compile(args[0], "<candidate>", "exec"), scope)
                result = None
            else:
                result = scope[name](*args)
            output = json.dumps({"value": result}, allow_nan=False)
        except Exception as exc:
            output = json.dumps({"error": type(exc).__name__ + ": " + str(exc)[:250]})
        print(output, flush=True)
