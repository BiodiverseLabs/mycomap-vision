"""Wait until the shared laptop is free for GPU work: no other Python process on the GPU and no
test suite running (a CPU-only suite never shows in nvidia-smi). Looking once and going on is
not a gate, so this returns only after three clear looks in a row."""
import os, subprocess, time

SUITES = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
          "Where-Object {$_.CommandLine -match 'pytest|runner.py'} | ForEach-Object {$_.ProcessId}")


def others():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout
    suites = subprocess.run(["powershell", "-NoProfile", "-Command", SUITES],
                            capture_output=True, text=True, check=True).stdout.split()
    me = str(os.getpid())                   # a second wait in one run would find itself
    return ([x for x in out.splitlines() if "python" in x.lower() and x.split(",")[0].strip() != me]
            + [f"suite {p}" for p in suites])


def wait(say=print):
    clear, told = 0, False
    while clear < 3:
        if others():
            clear = 0
            if not told:
                say("the laptop is busy (GPU or a test suite); waiting", flush=True)
                told = True
            time.sleep(60)
        else:
            clear += 1
            time.sleep(10)
    say("GPU clear", flush=True)
