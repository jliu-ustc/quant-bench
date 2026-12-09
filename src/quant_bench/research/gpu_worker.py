"""Trusted Linux GPU entry point. No benchmark package or scheduler client is needed."""
import ctypes as C
import errno
import json
import os
from pathlib import Path
import platform
import resource
import signal
import socket
import subprocess
import sys
import tempfile
import time


def isolate(root, tmp):
    """Install inherited kernel restrictions before opening any submitted Python."""
    if platform.machine() not in ("x86_64", "aarch64"):
        raise RuntimeError("unsupported syscall ABI")
    libc = C.CDLL(None, use_errno=True)
    sc = C.CDLL("libseccomp.so.2")
    if os.geteuid() == 0:
        os.setgroups([])
        os.setgid(65534)
        os.setuid(65534)
    if libc.prctl(38, 1, 0, 0, 0) != 0:
        raise RuntimeError("no_new_privs failed")
    abi = libc.syscall(444, 0, 0, 1)
    if abi < 1:
        raise RuntimeError("requires Landlock")
    # Older kernels need a separate seccomp guard for truncate(2).
    rights = (1 << min(15, 12 + abi)) - 1
    mask = C.c_uint64(rights)
    fd = libc.syscall(444, C.byref(mask), C.sizeof(mask), 0)
    if fd < 0:
        raise RuntimeError("cannot build filesystem policy")

    class Beneath(C.Structure):
        _pack_ = 1
        _fields_ = [("allowed", C.c_uint64), ("parent", C.c_int)]

    def allow(path, permitted):
        if not path.exists():
            return
        opened = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            if not path.is_dir():
                permitted &= 7 | (1 << 14)
            if libc.syscall(445, fd, 1, C.byref(Beneath(permitted & rights, opened)), 0):
                raise RuntimeError("cannot install path rule")
        finally:
            os.close(opened)

    for p in ("/usr", "/lib", "/lib64", "/bin", "/opt/conda", "/opt/nvidia",
              "/etc/ld.so.cache", "/etc/localtime", "/etc/alternatives",
              "/sys/devices", "/sys/bus/pci", "/proc/driver/nvidia", "/proc/cpuinfo",
              "/proc/meminfo", "/dev/urandom", "/dev/random", "/proc/devices", "/proc/modules",
              "/proc/version", "/proc/self/maps", "/proc/self/status", "/proc/self/limits",
              "/proc/self/stat", "/proc/self/statm", "/proc/self/numa_maps", "/proc/self/cgroup",
              "/proc/self/mountinfo", "/proc/sys/vm", "/proc/sys/kernel/osrelease", "/sys/class",
              "/sys/dev", "/sys/kernel/mm"):
        allow(Path(p), 13)
    # libcuda names its own helper threads via /proc/self/task/<tid>/comm.
    # Grant only file writes within this process's task tree, never /proc as a whole.
    allow(Path("/proc/self/task"), (1 << 1) | (1 << 14))
    for p in [Path("/dev/null"), *Path("/dev").glob("nvidia*")]:
        allow(p, 14)
    for p in (root/"input", root/"code"):
        allow(p, 12)
    for p in (tmp, root/"output"):
        allow(p, sum(1 << i for i in (1, 2, 3, 4, 5, 7, 8, 14)))
    if libc.syscall(446, fd, 0):
        raise RuntimeError("cannot activate filesystem policy")
    os.close(fd)
    sc.seccomp_init.restype = C.c_void_p
    ctx = C.c_void_p(sc.seccomp_init(0x7fff0000))
    if not ctx:
        raise RuntimeError("cannot build syscall policy")
    # CUDA creates local sequence-packet sockets. All network families remain
    # blocked. Deny connections to other processes, even over a local socket.
    class Cmp(C.Structure):
        _fields_ = [("arg", C.c_uint), ("op", C.c_uint), ("mask", C.c_uint64), ("value", C.c_uint64)]
    family = Cmp(0, 1, socket.AF_UNIX, 0)  # SCMP_CMP_NE
    number = sc.seccomp_syscall_resolve_name(b"socket")
    if number < 0 or sc.seccomp_rule_add_array(ctx, 0x50000 | errno.EPERM, number, 1, C.byref(family)):
        raise RuntimeError("cannot block network sockets")
    deny = ("connect sendto sendmsg sendmmsg "
            "ptrace process_vm_readv process_vm_writev pidfd_getfd pidfd_send_signal "
            "io_uring_setup io_uring_enter io_uring_register mount umount2 pivot_root "
            "open_by_handle_at move_mount open_tree setns unshare bpf keyctl add_key "
            "request_key perf_event_open kexec_load setsid setpgid kill tkill "
            "init_module finit_module delete_module reboot userfaultfd")
    for name in deny.split():
        number = sc.seccomp_syscall_resolve_name(name.encode())
        if number >= 0 and sc.seccomp_rule_add(ctx, 0x50000 | errno.EPERM, number, 0):
            raise RuntimeError("cannot set syscall rule")
    if abi < 3:
        for name in (b"truncate", b"truncate64", b"openat2", b"creat"):
            number = sc.seccomp_syscall_resolve_name(name)
            if number >= 0 and sc.seccomp_rule_add(ctx, 0x50000 | errno.EPERM, number, 0):
                raise RuntimeError("cannot protect read-only files")
        for name, arg in ((b"open", 1), (b"openat", 2)):
            number = sc.seccomp_syscall_resolve_name(name)
            cond = Cmp(arg, 7, os.O_TRUNC | os.O_ACCMODE, os.O_TRUNC)
            if number >= 0 and sc.seccomp_rule_add_array(ctx, 0x50000 | errno.EPERM, number, 1, C.byref(cond)):
                raise RuntimeError("cannot protect read-only opens")
    if sc.seccomp_load(ctx):
        raise RuntimeError("cannot activate syscall policy")
    sc.seccomp_release(ctx)
    for p in (root/"worker.py", Path("/var/run/secrets/kubernetes.io/serviceaccount/token"),
              Path("/proc/1/environ"), Path("/etc/passwd")):
        try:
            os.close(os.open(p, os.O_RDONLY))
        except (PermissionError, FileNotFoundError):
            continue
        raise RuntimeError("unexpected read access")
    try:
        socket.socket()
    except PermissionError:
        pass
    else:
        raise RuntimeError("unexpected network access")
    try:
        os.close(os.open(root/"input"/".probe", os.O_WRONLY | os.O_CREAT | os.O_EXCL))
    except PermissionError:
        pass
    else:
        raise RuntimeError("training data writable")


def child(root, tmp, limit, seed):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))
    os.chdir(root/"code")
    isolate(root, tmp)
    env = dict(PATH="/usr/local/bin:/usr/bin:/bin", HOME=str(tmp), TMPDIR=str(tmp),
               QB_TRAIN_DIR=str(root/"input"/"train"), QB_OUTPUT_DIR=str(root/"output"),
               QB_SEED=seed, PYTHONHASHSEED=seed, PYTHONDONTWRITEBYTECODE="1")
    for key in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH"):
        if key in os.environ:
            env[key] = os.environ[key]
    # Probe with the same identity and kernel policy that the trainer inherits.
    driver = C.CDLL("libcuda.so.1")
    count = C.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(C.byref(count)) or count.value != 1:
        raise RuntimeError("isolated CUDA initialization failed")
    print("QB_ISOLATED", flush=True)
    os.umask(0o022)
    os.execve(sys.executable, [sys.executable, "-s", "-u", "train.py"], env)


def main():
    root = Path(__file__).resolve().parent
    cfg = json.loads((root/"limits.json").read_text())
    started = time.monotonic()
    meta = dict(start_time=time.time(), isolated=False)
    def save():
        (root/"metadata.tmp").write_text(json.dumps(meta))
        (root/"metadata.tmp").replace(root/"metadata.json")
    save()
    output = root/"output"
    cards = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                     text=True, timeout=10).strip().splitlines()
    if len(cards) != 1:
        raise RuntimeError("expected one GPU")
    meta.update(gpu=cards[0], cuda=subprocess.check_output(["nvidia-smi"], timeout=10, text=True)
                .split("CUDA Version:")[-1].split("|")[0].strip()[:12])
    save()
    limit = cfg["max_output_bytes"]
    log = root/"train.log"
    with tempfile.TemporaryDirectory() as temp, log.open("wb") as stream:
        tmp = Path(temp)
        for folder in (tmp, output):
            if os.geteuid() == 0:
                os.chown(folder, 65534, 65534)
            folder.chmod(0o755 if folder == output else 0o700)
        proc = subprocess.Popen([sys.executable, "-I", "-u", __file__, str(tmp), str(limit), str(cfg["seed"])],
                                stdin=subprocess.DEVNULL, stdout=stream, stderr=stream, start_new_session=True,
                                env={k:os.environ[k] for k in ("CUDA_VISIBLE_DEVICES","LD_LIBRARY_PATH","PATH") if k in os.environ})
        try:
            while proc.poll() is None:
                if time.monotonic() - started >= cfg["timeout"]:
                    meta["timeout"] = True
                    break
                size = 0
                for i, path in enumerate(output.rglob("*")):
                    try:
                        size += path.lstat().st_size
                    except FileNotFoundError:
                        continue
                    if i >= 1024 or size > limit:
                        raise RuntimeError("output quota exceeded")
                time.sleep(.25)
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            with log.open("rb") as f:
                meta.update(isolated=f.readline(32).strip() == b"QB_ISOLATED",
                            elapsed=time.monotonic()-started, exit_code=proc.returncode)
            save()
    return 0 if meta["isolated"] and proc.returncode == 0 and not meta.get("timeout") else 1


if __name__ == "__main__":
    if len(sys.argv) == 4:
        child(Path(__file__).resolve().parent, Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
    else:
        sys.exit(main())
