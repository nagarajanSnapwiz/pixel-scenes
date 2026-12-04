"""True if another agent's model process (constrained_gen / mlx_lm / node e2e) is actually computing: matching python/node processes (shell wrappers whose command
line merely mentions the names are ignored) whose CPU time advances during a 3 s window."""
import subprocess, time, os
PAT = "constrained_gen|test_constrained_e2e|constrained_eval|constrained_compare"
def _cpu(pid):
    s = subprocess.run(["ps", "-o", "cputime=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    if not s: return None
    m, sec = s.split(":"); return int(m) * 60 + float(sec)
def procs():
    out = []
    for p in subprocess.run(["pgrep", "-f", PAT], capture_output=True, text=True).stdout.split():
        if int(p) == os.getpid(): continue
        comm = subprocess.run(["ps", "-o", "comm=", "-p", p], capture_output=True, text=True).stdout.strip().lower()
        if any(x in comm for x in ("python", "node")): out.append(p)
    return out
def busy(window=3.0):
    ps = procs()
    if not ps: return False
    a = {p: _cpu(p) for p in ps}; time.sleep(window)
    return any((_cpu(p) or 0) - (a[p] or 0) > 0.3 for p in ps)
if __name__ == "__main__":
    print(busy())
