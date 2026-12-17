#!/usr/bin/env python3
"""Unattended session in which Claude Fable 5.2 designs and trains a neural network on this machine's GPU.

The model gets tools that run commands in a locked-down bubblewrap sandbox here: no network; only /usr, the Python
interpreter, the PyTorch environment (.venv-nn), the training and validation arrays (read-only, /data) and a work
folder (/work) are visible; the home folder, the API key, the project and the TEST arrays are not. All sandbox
processes share one memory limit. Participant data never leave the machine: only what the model's commands print is
sent to the API, with participant ids masked.

Limits enforced here, not by the model: API cost (--max-usd), GPU time in total and per job, /work size, one GPU
process at a time. The session ends when the model calls finish and the acceptance check passes (predict.py is run
on the validation split in a stricter sandbox and scored), or when a budget runs out.

Record kept in OUT_DIR (everything needed to audit or replay the session):
  session.json           settings, hashes of the system prompt, tools, data manifest, environment
  transcript.jsonl       every model reply (all content blocks, with thinking summaries and usage) and tool result
  messages_chNN.json     the exact message list of each chapter (used to resume)
  state.json             cost, GPU seconds, jobs, chapter, status
  progress.log           one readable line per turn
  acceptance*.json       results of the acceptance checks
and in WORK_DIR: .calls/ (every shell command and its full output), jobs/ (every job's command, log and timing), and
whatever the model writes (notebook, runs, final deliverable).

Conversation handling follows the rules for claude-fable-5-2: the system prompt and tools never change within a
conversation, messages are only appended, and every reply is sent back exactly as received (the API rejects edited
history). When the conversation grows long the model is asked to update its notebook and a new conversation
("chapter") starts from the notebook. Prompt caching uses the 1-hour lifetime because waits between turns are long;
waits are cut so the next request starts within that hour. No fallback model: a refusal stops the session, so that
every step is by the pinned model.

Usage: .venv/bin/python -I src/nn_agent.py OUT_DIR WORK_DIR --key-file K [--resume] [--max-usd 97]
       [--gpu-hours 48] [--job-hours 4] [--work-gb 100] [--system prompts/nn_system_v1.md] [--effort high]
"""
import argparse, hashlib, json, os, re, signal, subprocess, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_claude import read_key

MODEL = "claude-fable-5-2"
PRICE = {"in": 8.0, "out": 40.0, "w5m": 10.0, "w1h": 16.0, "read": 0.20}   # US$ per million tokens (2026-12-07)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "derived", "nn_raw")
INFO = os.path.join(ROOT, "data", "derived", "nn_session", "info")
VENV_NN = os.path.join(ROOT, ".venv-nn")
SLICE = "fablenn.slice"
MEM_MAX, SWAP_MAX = "24G", "2G"
ROLL_AT, ROLL_HARD = 250_000, 450_000      # prompt tokens at which a handover is requested / forced
CACHE_WINDOW = 3000                         # seconds from the start of a request within which the next must start
OUT_HEAD, OUT_TAIL = 2500, 5500             # characters of a long tool output shown to the model
GPU_DEVS = ["/dev/nvidia0", "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools", "/dev/nvidia-modeset"]
ID_MASK = re.compile(r"\b(?:tr|va|te|val|test|v|t)[-_]?\d{4,6}\b")   # replaced at start-up by the real id shapes

TOOLS = [
    {"name": "shell",
     "description": (
         "Run a bash command in the sandbox and wait for it to finish. The working directory is /work. Use it to look "
         "at the data, run quick tests and analyse results. For anything that runs longer than a few minutes use "
         "start_job. Returns the exit code, the run time and the combined standard output and error. Output longer "
         "than 8,000 characters is shortened to its first 2,500 and last 5,500 characters; the full text is then in "
         "the file named in the result. Participant ids in the output are masked. With gpu=true the command can use "
         "the GPU; its run time counts toward the GPU budget, and it is refused while a GPU job is running."),
     "input_schema": {"type": "object", "properties": {
         "command": {"type": "string", "description": "The bash command or script text to run."},
         "timeout_s": {"type": "integer", "description": "Time limit in seconds; default 300, at most 1800."},
         "gpu": {"type": "boolean", "description": "Give the command the GPU. Default false."}},
         "required": ["command"]}},
    {"name": "write_file",
     "description": (
         "Write text to a file under /work, creating folders as needed. Use it for scripts, configurations and the "
         "notebook; it avoids quoting problems of shell here-documents. With append=true the text is added to the end "
         "of the file instead of replacing it."),
     "input_schema": {"type": "object", "properties": {
         "path": {"type": "string", "description": "Absolute path starting with /work/."},
         "content": {"type": "string", "description": "The text to write."},
         "append": {"type": "boolean", "description": "Append instead of overwrite. Default false."}},
         "required": ["path", "content"]}},
    {"name": "start_job",
     "description": (
         "Start a long-running bash command in the background (training, building a cache) and return its job id at "
         "once. The working directory is /work; standard output and error go to /work/jobs/<job id>/log.txt. The job "
         "is killed without warning when it reaches its time limit, so long training should save checkpoints and be "
         "able to resume. With gpu=true (the default) the job has the GPU and its whole run time counts toward the "
         "GPU budget. At most one GPU job and one CPU-only job run at a time."),
     "input_schema": {"type": "object", "properties": {
         "name": {"type": "string", "description": "Short name for the job (letters, digits, dash, underscore)."},
         "command": {"type": "string", "description": "The bash command to run."},
         "max_hours": {"type": "number", "description": "Time limit in hours; at most the per-job limit."},
         "gpu": {"type": "boolean", "description": "Give the job the GPU. Default true."}},
         "required": ["name", "command", "max_hours"]}},
    {"name": "wait_job",
     "description": (
         "Wait until a job ends or until max_wait_s seconds have passed, whichever comes first, then return the job's "
         "status, its elapsed time and the end of its log. Waiting costs nothing, so prefer one long wait to repeated "
         "short checks. The wait can return a little earlier than asked; call it again to keep waiting."),
     "input_schema": {"type": "object", "properties": {
         "job_id": {"type": "string", "description": "The job id returned by start_job."},
         "max_wait_s": {"type": "integer", "description": "Longest wait in seconds; default 1800, at most 2700. 0 returns the status at once."},
         "tail_chars": {"type": "integer", "description": "Characters from the end of the log to return; default 2000, at most 6000."}},
         "required": ["job_id"]}},
    {"name": "stop_job",
     "description": "Stop a running job now. Its GPU time up to this moment is counted.",
     "input_schema": {"type": "object", "properties": {
         "job_id": {"type": "string", "description": "The job id returned by start_job."}}, "required": ["job_id"]}},
    {"name": "check_deliverable",
     "description": (
         "Run the acceptance check on /work/final without ending the session: predict.py is run on the validation "
         "split in a fresh, stricter sandbox (it sees only the split's minutes.f32, days.parquet and people.parquet "
         "under /data/validation, /work/final read-only, and a writable output folder; no labels, no /data/info, no "
         "other part of /work), with the GPU and a 30-minute limit, and the predictions are scored. Returns the "
         "validation skill overall and by domain, or the error. Its run time counts toward the GPU budget."),
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "finish",
     "description": (
         "Call this when /work/final holds the complete deliverable and the notebook is up to date. It runs the same "
         "acceptance check as check_deliverable. If the check passes, the session ends after your final message; if "
         "it fails, you get the error and the session continues."),
     "input_schema": {"type": "object", "properties": {
         "summary": {"type": "string", "description": "One or two sentences on what the final model is."}},
         "required": ["summary"]}},
]


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def sha(text):
    return hashlib.sha256(text.encode("utf-8") if isinstance(text, str) else text).hexdigest()


def file_sha(path, buf=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            x = f.read(buf)
            if not x:
                return h.hexdigest()
            h.update(x)


def cost(u):
    cc = u.get("cache_creation") or {}
    w1h, w5m = cc.get("ephemeral_1h_input_tokens") or 0, cc.get("ephemeral_5m_input_tokens") or 0
    tot = u.get("cache_creation_input_tokens") or 0
    if w1h + w5m != tot:           # no breakdown given: price every written token at the dearer 1-hour rate
        w1h, w5m = tot, 0
    return ((u.get("input_tokens") or 0) * PRICE["in"] + w5m * PRICE["w5m"] + w1h * PRICE["w1h"]
            + (u.get("cache_read_input_tokens") or 0) * PRICE["read"] + (u.get("output_tokens") or 0) * PRICE["out"]) / 1e6


def prompt_tokens(u):
    return (u.get("input_tokens") or 0) + (u.get("cache_creation_input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def python_binds():
    """Read-only binds for the interpreter behind .venv-nn: its lib folder and the python executables only (not the
    rest of the installation it lives in)."""
    link = os.path.join(VENV_NN, "bin", "python")
    real = os.path.realpath(link)
    home = os.path.dirname(os.path.dirname(real))
    out = ["--ro-bind", os.path.join(home, "lib"), os.path.join(home, "lib")]
    seen, p = set(), link
    while os.path.islink(p):                       # every link of the chain that lies outside the venv
        p = os.path.join(os.path.dirname(p), os.readlink(p))
        p = os.path.normpath(p)
        if not p.startswith(VENV_NN) and p not in seen:
            seen.add(p)
            out += ["--ro-bind", os.path.realpath(p), p]
    if real not in seen:
        out += ["--ro-bind", real, real]
    return out


def sandbox_cmd(unit, command, gpu, mounts, cwd="/work", home="/work"):
    """mounts: list of (flag, source, destination) with flag '--ro-bind' or '--bind'."""
    cmd = ["systemd-run", "--user", "--scope", "--quiet", "--collect", f"--unit={unit}", f"--slice={SLICE}", "--",
           "bwrap", "--unshare-all", "--die-with-parent", "--new-session",
           "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
           "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin",
           "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"]
    cmd += python_binds() + ["--ro-bind", VENV_NN, VENV_NN]
    for flag, src, dst in mounts:
        cmd += [flag, src, dst]
    cmd += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", cwd]
    if gpu:
        for d in GPU_DEVS:
            if os.path.exists(d):
                cmd += ["--dev-bind", d, d]
    cmd += ["--clearenv", "--setenv", "HOME", home, "--setenv", "PATH", f"{VENV_NN}/bin:/usr/bin",
            "--setenv", "PYTHONUNBUFFERED", "1", "--setenv", "LANG", "C.UTF-8", "--setenv", "TMPDIR", "/tmp"]
    if not gpu:
        cmd += ["--setenv", "CUDA_VISIBLE_DEVICES", ""]
    return cmd + ["/usr/bin/bash", "-c", command]


def kill_tree(proc):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=8)
            return
        except subprocess.TimeoutExpired:
            continue


class Session:
    def __init__(self, a):
        self.a = a
        self.out, self.work = os.path.abspath(a.out_dir), os.path.abspath(a.work_dir)
        self.lock = threading.RLock()
        self.procs = {}                         # job id -> Popen
        self.stop_flag = False
        self.unit_n = 0
        self.du_cache = (0.0, 0.0)
        self.last_request_start = time.time()
        self.mounts = [("--ro-bind", os.path.join(RAW, "train"), "/data/train"),
                       ("--ro-bind", os.path.join(RAW, "validation"), "/data/validation"),
                       ("--ro-bind", INFO, "/data/info"), ("--bind", self.work, "/work")]
        self.state_path = os.path.join(self.out, "state.json")
        self.tr = None

    # ---------- bookkeeping
    def save(self):
        with self.lock:
            for j in self.state["jobs"].values():
                if j["status"] == "running":
                    j["last_seen"] = time.time()
            write_json(self.state_path, self.state)

    def log(self, line):
        line = f"[{now()}] {line}"
        print(line, flush=True)
        with open(os.path.join(self.out, "progress.log"), "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def record(self, obj):
        obj = {"time": now(), "chapter": self.state["chapter"], **obj}
        self.tr.write(json.dumps(obj) + "\n")
        self.tr.flush()

    def unit(self):
        self.unit_n += 1
        return f"fablenn-{os.getpid()}-{self.unit_n}"

    def work_gb(self):
        t, v = self.du_cache
        if time.time() - t > 60:
            r = subprocess.run(["du", "-sb", self.work], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            v = int(r.stdout.split()[0]) / 1e9 if r.stdout.split() else 0.0
            self.du_cache = (time.time(), v)
        return v

    def gpu_used(self):
        with self.lock:
            s = self.state["gpu_seconds"]
            for j in self.state["jobs"].values():
                if j["status"] == "running" and j["gpu"]:
                    s += time.time() - j["start"]
            return s

    def gpu_busy(self):
        with self.lock:
            return [k for k, j in self.state["jobs"].items() if j["status"] == "running" and j["gpu"]]

    def footer(self):
        with self.lock:
            run = [f"{k} ({'GPU' if j['gpu'] else 'CPU'}, {(time.time() - j['start']) / 3600:.2f} of {j['limit_s'] / 3600:.2f} h)"
                   for k, j in self.state["jobs"].items() if j["status"] == "running"]
        return (f"\n[status {now()} | GPU {self.gpu_used() / 3600:.2f} of {self.a.gpu_hours:g} h used | API US${self.state['usd']:.2f} "
                f"of {self.a.max_usd:g} | /work {self.work_gb():.1f} of {self.a.work_gb:g} GB | running: {', '.join(run) or 'nothing'}]")

    def mask(self, text):
        return ID_MASK.sub("[participant id]", text)

    def clip(self, text, full_path=None):
        if len(text) <= OUT_HEAD + OUT_TAIL:
            return text
        note = f"\n[... {len(text) - OUT_HEAD - OUT_TAIL:,} characters left out" + (f"; full output in {full_path}" if full_path else "") + " ...]\n"
        return text[:OUT_HEAD] + note + text[-OUT_TAIL:]

    # ---------- tools
    def t_shell(self, inp, n):
        command = inp.get("command")
        if not isinstance(command, str) or not command.strip():
            return "error: no command given"
        gpu = bool(inp.get("gpu"))
        timeout = max(5, min(int(inp.get("timeout_s") or 300), 1800))
        if gpu:
            if self.gpu_busy():
                return f"error: the GPU is in use by job {self.gpu_busy()[0]}; wait for it, stop it, or run without gpu"
            left = self.a.gpu_hours * 3600 - self.gpu_used()
            if left < 30:
                return "error: the GPU budget is used up"
            timeout = int(min(timeout, left))
        calls = os.path.join(self.work, ".calls")
        os.makedirs(calls, exist_ok=True)
        open(os.path.join(calls, f"{n:04d}.sh"), "w", encoding="utf-8").write(command)
        outp = os.path.join(calls, f"{n:04d}.out")
        t0, killed = time.time(), False
        with open(outp, "wb") as f:
            p = subprocess.Popen(sandbox_cmd(self.unit(), command, gpu, self.mounts), stdout=f, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
            try:
                rc = p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                kill_tree(p)
                rc, killed = -9, True
        secs = time.time() - t0
        if gpu:
            with self.lock:
                self.state["gpu_seconds"] += secs
        text = self.mask(open(outp, "rb").read().decode("utf-8", "replace"))
        if killed:
            text += f"\n[killed: time limit of {timeout} s reached]"
        return f"exit code {rc}; {secs:.0f} s\n" + self.clip(text, f"/work/.calls/{n:04d}.out")

    def host_path(self, path):
        if not isinstance(path, str) or not path.startswith("/work/"):
            return None
        real = os.path.realpath(os.path.join(self.work, path[len("/work/"):]))
        return real if real.startswith(self.work + os.sep) else None

    def t_write_file(self, inp, n):
        path, content = inp.get("path"), inp.get("content")
        real = self.host_path(path)
        if real is None or not isinstance(content, str):
            return "error: path must be a file under /work/ and content must be text"
        if self.work_gb() > self.a.work_gb:
            return f"error: /work is over its {self.a.work_gb:g} GB limit; delete something first"
        os.makedirs(os.path.dirname(real), exist_ok=True)
        with open(real, "a" if inp.get("append") else "w", encoding="utf-8") as f:
            f.write(content)
        return f"{'appended to' if inp.get('append') else 'wrote'} {path}: {len(content):,} characters; file is now {os.path.getsize(real):,} bytes"

    def t_start_job(self, inp, n):
        name, command = str(inp.get("name") or ""), inp.get("command")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name) or not isinstance(command, str) or not command.strip():
            return "error: give a name (letters, digits, dash, underscore; at most 40) and a command"
        gpu = inp.get("gpu", True) is not False
        try:
            hours = float(inp.get("max_hours"))
        except (TypeError, ValueError):
            return "error: max_hours must be a number"
        limit = min(max(hours, 0.01), self.a.job_hours) * 3600
        with self.lock:
            running = [j for j in self.state["jobs"].values() if j["status"] == "running"]
            if gpu and any(j["gpu"] for j in running):
                return f"error: GPU job {self.gpu_busy()[0]} is still running; one GPU job at a time"
            if not gpu and any(not j["gpu"] for j in running):
                return "error: a CPU-only job is still running; one at a time"
        if self.work_gb() > self.a.work_gb:
            return f"error: /work is over its {self.a.work_gb:g} GB limit; delete something first"
        if gpu:
            left = self.a.gpu_hours * 3600 - self.gpu_used()
            if left < 120:
                return "error: the GPU budget is used up; no further GPU job can start"
            limit = min(limit, left)
        with self.lock:
            jid = f"j{len(self.state['jobs']) + 1:03d}_{name}"
            jdir = os.path.join(self.work, "jobs", jid)
            os.makedirs(jdir, exist_ok=True)
            open(os.path.join(jdir, "command.sh"), "w", encoding="utf-8").write(command)
            f = open(os.path.join(jdir, "log.txt"), "wb")
            p = subprocess.Popen(sandbox_cmd(self.unit(), command, gpu, self.mounts), stdout=f, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
            f.close()
            self.state["jobs"][jid] = {"name": name, "gpu": gpu, "start": time.time(), "start_text": now(), "limit_s": limit,
                                       "status": "running", "end": None, "exit": None, "seconds": None,
                                       "command_sha256": sha(command)}
            self.procs[jid] = p
            self.save()
        threading.Thread(target=self.watch, args=(jid, p, limit), daemon=True).start()
        return (f"started job {jid} ({'GPU' if gpu else 'CPU only'}); time limit {limit / 3600:.2f} h; log: /work/jobs/{jid}/log.txt")

    def watch(self, jid, p, limit):
        status = "finished"
        try:
            rc = p.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            kill_tree(p)
            rc, status = -9, "killed at its time limit"
        self.close_job(jid, rc, status)

    def close_job(self, jid, rc, status):
        with self.lock:
            j = self.state["jobs"][jid]
            if j["status"] != "running":
                return
            j["end"], j["exit"] = time.time(), rc
            j["seconds"] = j["end"] - j["start"]
            j["status"] = j.pop("pending_status", None) or (status if (rc == 0 or status != "finished") else "failed")
            if j["gpu"]:
                self.state["gpu_seconds"] += j["seconds"]
            write_json(os.path.join(self.work, "jobs", jid, "meta.json"), j)
            self.procs.pop(jid, None)
            self.save()
        self.log(f"job {jid} ended: {j['status']}, exit {rc}, {j['seconds'] / 3600:.2f} h")

    def job_report(self, jid, tail):
        with self.lock:
            j = dict(self.state["jobs"][jid])
        el = (j["end"] or time.time()) - j["start"]
        head = (f"job {jid}: {j['status']}" + (f", exit code {j['exit']}" if j["exit"] is not None else "") +
                f"; elapsed {el / 3600:.2f} h of {j['limit_s'] / 3600:.2f} h limit")
        if j["status"] == "running" and j["gpu"]:
            r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu", "--format=csv,noheader"],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            head += f"; GPU now: {r.stdout.strip()} (utilisation, memory, temperature)"
        logp = os.path.join(self.work, "jobs", jid, "log.txt")
        text = ""
        if os.path.exists(logp):
            size = os.path.getsize(logp)
            with open(logp, "rb") as f:
                f.seek(max(0, size - 4 * tail))
                text = f.read().decode("utf-8", "replace")[-tail:]
            head += f"; log {size:,} bytes"
        return head + "\n--- end of log ---\n" + self.mask(text)

    def t_wait_job(self, inp, n):
        jid = str(inp.get("job_id") or "")
        if jid not in self.state["jobs"]:
            return f"error: unknown job id {jid!r}; known: {', '.join(self.state['jobs']) or 'none'}"
        wait = max(0, min(int(inp.get("max_wait_s") if inp.get("max_wait_s") is not None else 1800), 2700))
        tail = max(200, min(int(inp.get("tail_chars") or 2000), 6000))
        # keep the prompt cache alive: the next request must start within CACHE_WINDOW of the previous one's start
        until = min(time.time() + wait, max(time.time() + 20, self.last_request_start + CACHE_WINDOW))
        k = 0
        while time.time() < until and not self.stop_flag:
            with self.lock:
                if self.state["jobs"][jid]["status"] != "running":
                    break
            time.sleep(2)
            k += 1
            if k % 30 == 0:
                self.save()                      # heartbeat, so a resumed session knows how long jobs had run
        return self.job_report(jid, tail)

    def t_stop_job(self, inp, n):
        jid = str(inp.get("job_id") or "")
        if jid not in self.state["jobs"]:
            return f"error: unknown job id {jid!r}"
        p = self.procs.get(jid)
        with self.lock:
            if self.state["jobs"][jid]["status"] != "running" or p is None:
                return self.job_report(jid, 500)
            self.state["jobs"][jid]["pending_status"] = "stopped"
        kill_tree(p)
        for _ in range(50):
            with self.lock:
                if self.state["jobs"][jid]["status"] != "running":
                    break
            time.sleep(0.2)
        return self.job_report(jid, 500)

    def acceptance(self, final):
        """Run /work/final/predict.py on validation in a stricter sandbox and score it. Returns (passed, text)."""
        fdir = os.path.join(self.work, "final")
        missing = [f for f in ("predict.py", "train.py", "README.md") if not os.path.isfile(os.path.join(fdir, f))]
        if missing:
            return False, f"error: /work/final is missing {', '.join(missing)}"
        if self.gpu_busy():
            return False, f"error: GPU job {self.gpu_busy()[0]} is running; the check needs the GPU. Wait for it or stop it."
        left = self.a.gpu_hours * 3600 - self.gpu_used()
        k = self.state["acceptance_runs"] = self.state.get("acceptance_runs", 0) + 1
        outdir = os.path.join(self.out, f"acceptance_{k:02d}")
        os.makedirs(outdir, exist_ok=True)
        val = os.path.join(RAW, "validation")
        mounts = [("--ro-bind", os.path.join(val, f), f"/data/validation/{f}") for f in ("minutes.f32", "days.parquet", "people.parquet")]
        mounts += [("--ro-bind", fdir, "/work/final"), ("--bind", outdir, "/out")]
        cmd = "python /work/final/predict.py --data /data/validation --out /out/pred_validation.csv"
        t0, killed = time.time(), False
        timeout = 1800 if left > 1800 else max(60, left)
        with open(os.path.join(outdir, "log.txt"), "wb") as f:
            p = subprocess.Popen(sandbox_cmd(self.unit(), cmd, left > 60, mounts, cwd="/work/final", home="/tmp"), stdout=f,
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
            try:
                rc = p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                kill_tree(p)
                rc, killed = -9, True
        secs = time.time() - t0
        with self.lock:
            self.state["gpu_seconds"] += secs
        log = self.mask(open(os.path.join(outdir, "log.txt"), "rb").read().decode("utf-8", "replace"))
        res = {"run": k, "final_call": final, "exit": rc, "seconds": round(secs), "killed": killed, "time": now()}
        ok, text = False, ""
        pred = os.path.join(outdir, "pred_validation.csv")
        if killed:
            text = f"error: predict.py did not finish within {timeout} s on the validation split"
        elif rc != 0 or not os.path.exists(pred):
            text = f"error: predict.py exited with code {rc}" + ("" if os.path.exists(pred) else " and wrote no output file")
        else:
            try:
                import pandas as pd
                sys.path.insert(0, os.path.join(ROOT, "src", "nn_sandbox_files"))
                from score import score_table
                P = pd.read_csv(pred, index_col=0)
                P.index = P.index.astype(str)
                sc = score_table(P, labels=pd.read_parquet(os.path.join(val, "labels.parquet")),
                                 sheet=pd.read_csv(os.path.join(INFO, "task_sheet.csv")),
                                 people=pd.read_parquet(os.path.join(val, "people.parquet")))
                res["score"] = sc
                res["final_sha256"] = {os.path.relpath(os.path.join(dp, f), fdir): file_sha(os.path.join(dp, f))
                                       for dp, _, fs in os.walk(fdir) for f in sorted(fs)}
                ok = True
                text = (f"acceptance check passed: predict.py ran in {secs:.0f} s; validation skill {sc['overall_skill_pct']:+.2f}%; "
                        "by domain: " + ", ".join(f"{d} {v:+.2f}" for d, v in sc["domain_skill_pct"].items()) +
                        "\nper item (metric / reference): " +
                        "; ".join(f"{r['task']} {r['metric']:.3f}/{r['reference']:.3f}" for r in sc["items"]))
            except Exception as e:                     # scoring problems are reported to the model, not raised
                text = f"error: predictions could not be scored: {type(e).__name__}: {e}"
        res["passed"] = ok
        write_json(os.path.join(self.out, f"acceptance_{k:02d}.json"), res)
        if not ok:
            text += "\n--- end of predict.py output ---\n" + log[-3000:]
        return ok, text

    def t_check_deliverable(self, inp, n):
        return self.acceptance(False)[1]

    def t_finish(self, inp, n):
        with self.lock:
            running = [k for k, j in self.state["jobs"].items() if j["status"] == "running"]
        if running:
            return f"error: job {running[0]} is still running; wait for it or stop it before finishing"
        ok, text = self.acceptance(True)
        if ok:
            self.state["accepted"] = True
            self.state["finish_summary"] = str(inp.get("summary") or "")
            text += "\nThe deliverable is accepted. Write your final message now; the session ends with it."
        return text

    def run_tool(self, name, inp, n):
        fn = getattr(self, f"t_{name}", None)
        if fn is None:
            return f"error: unknown tool {name!r}"
        if not isinstance(inp, dict):
            return "error: the tool input was not valid; send it again"
        try:
            return fn(inp, n)
        except Exception as e:                         # a tool failure must not end a two-day session
            return f"error inside the runner while handling {name}: {type(e).__name__}: {e}"

    # ---------- conversation
    def chapter_start_text(self, reason, carried=""):
        with self.lock:
            jobs = list(self.state["jobs"].items())[-15:]
        jl = "\n".join(f"- {k}: {j['status']}, {'GPU' if j['gpu'] else 'CPU'}, "
                       f"{((j['end'] or time.time()) - j['start']) / 3600:.2f} h" + (f", exit {j['exit']}" if j["exit"] is not None else "")
                       for k, j in jobs) or "- none yet"
        try:
            names = sorted(os.listdir(self.work))
        except FileNotFoundError:
            names = []
        listing = ", ".join(n + ("/" if os.path.isdir(os.path.join(self.work, n)) else "") for n in names[:80]) or "(empty)"
        nb_path = os.path.join(self.work, "NOTEBOOK.md")
        nb = open(nb_path, encoding="utf-8").read() if os.path.exists(nb_path) else ""
        if len(nb) > 60000:
            nb = nb[:60000] + "\n[notebook cut here by the runner: it is over 60,000 characters; shorten it]"
        c = self.state["chapter"]
        if c == 1:
            head = "The session starts now. /work is empty apart from what the runner creates. Begin."
        else:
            head = (f"Chapter {c} of the session starts here ({reason}). The earlier conversation is no longer visible "
                    "to you; your notebook and the files in /work are. Continue the work from the notebook.")
        text = f"[runner] {head}\n\nJobs so far (latest 15):\n{jl}\n\nTop level of /work: {listing}\n"
        if c > 1:
            text += f"\nContents of /work/NOTEBOOK.md:\n\n{nb or '(the notebook is empty)'}\n"
        if carried:
            text += f"\nResults of the tool calls you made just before the restart:\n{carried}\n"
        return text + self.footer()

    def new_chapter(self, reason, carried=""):
        self.state["chapter"] += 1
        self.state["handover_turn"] = None
        self.state["chapter_prompt_tokens"] = 0
        self.messages = [{"role": "user", "content": self.chapter_start_text(reason, carried)}]
        self.record({"kind": "chapter_start", "reason": reason, "user_text": self.messages[0]["content"]})
        self.persist()
        self.log(f"chapter {self.state['chapter']} started ({reason})")

    def persist(self):
        write_json(os.path.join(self.out, f"messages_ch{self.state['chapter']:02d}.json"), self.messages)
        self.save()

    def call_api(self, client, base):
        import anthropic
        delay = 30
        for attempt in range(1, 61):
            self.last_request_start = time.time()
            try:
                with client.messages.stream(messages=self.messages, **base) as s:
                    return s.get_final_message()
            except anthropic.RateLimitError as e:
                why = "rate limit"
            except anthropic.APIConnectionError as e:
                why = f"connection problem ({type(e).__name__})"
            except anthropic.APIStatusError as e:
                body = e.body if isinstance(e.body, dict) else {}
                etype = getattr(e, "type", None) or (body.get("error") or {}).get("type")
                code = getattr(e, "status_code", None)
                if (code is not None and code >= 500) or etype in ("overloaded_error", "api_error", "rate_limit_error", "timeout_error"):
                    why = f"server problem ({code}, {etype})"
                else:
                    raise
            except Exception as e:
                if type(e).__module__.split(".")[0] in ("httpx", "httpx2", "httpcore", "httpcore2", "h11", "ssl", "socket") \
                        or isinstance(e, (ConnectionError, TimeoutError)):
                    why = f"connection problem ({type(e).__name__})"
                else:
                    raise
            self.log(f"API call failed ({why}); attempt {attempt}; retrying in {delay} s")
            time.sleep(delay)
            delay = min(delay * 2, 900)
            if self.stop_flag:
                raise KeyboardInterrupt
        raise RuntimeError("the API stayed unavailable for too long")

    def notices(self):
        """One-off runner notices, added as text after the tool results of the newest user turn."""
        out = []
        s = self.state
        if s["chapter_prompt_tokens"] > ROLL_AT and s["handover_turn"] is None:
            s["handover_turn"] = s["turns"]
            out.append(f"[runner] The conversation has grown to about {s['chapter_prompt_tokens']:,} tokens and will be restarted. "
                       "Bring /work/NOTEBOOK.md fully up to date now (state of the work, decisions and their evidence, results "
                       "table, what is running, what comes next), then reply with the single line HANDOVER READY and no tool "
                       "call. The new conversation starts with the system prompt, the notebook and a status listing; jobs keep running.")
        if not s.get("warned_usd") and s["usd"] > 0.85 * self.a.max_usd:
            s["warned_usd"] = True
            out.append("[runner] 85% of the API budget is used. Make sure /work/final holds your best complete deliverable, "
                       "and move toward calling finish.")
        if not s.get("warned_gpu") and self.gpu_used() > 0.9 * self.a.gpu_hours * 3600:
            s["warned_gpu"] = True
            out.append("[runner] 90% of the GPU budget is used. Keep enough for the acceptance check (a few minutes).")
        return out

    def loop(self, client, base):
        s = self.state
        while not self.stop_flag:
            last = self.messages[-1]
            if last["role"] == "user":
                if s["usd"] >= self.a.max_usd - 0.75:
                    s["status"] = "stopped: API budget reached"
                    break
                if s["turns"] >= self.a.max_turns:
                    s["status"] = "stopped: turn limit reached"
                    break
                msg = self.call_api(client, base)
                u = msg.usage.to_dict()
                c = cost(u)
                s["usd"] += c
                s["turns"] += 1
                s["chapter_prompt_tokens"] = prompt_tokens(u)
                content = [b.to_dict() for b in msg.content]
                self.messages.append({"role": "assistant", "content": content})
                self.record({"kind": "assistant", "turn": s["turns"], "stop_reason": msg.stop_reason, "usage": u,
                             "usd": round(c, 4), "content": content})
                s["last_stop_reason"] = msg.stop_reason
                self.persist()
                texts = " ".join(b["text"] for b in content if b["type"] == "text").strip().replace("\n", " ")
                uses = [b["name"] for b in content if b["type"] == "tool_use"]
                self.log(f"ch{s['chapter']} turn {s['turns']}: {msg.stop_reason}; prompt {prompt_tokens(u):,} tok, out "
                         f"{u.get('output_tokens', 0):,}; US${s['usd']:.2f}; GPU {self.gpu_used() / 3600:.2f} h; tools {uses or '-'}"
                         + (f"; says: {texts[:300]}" if texts else ""))
                if msg.stop_reason == "refusal":
                    s["status"] = f"stopped: the model declined (stop_details {msg.stop_details.to_dict() if msg.stop_details else None})"
                    break
                continue

            # the newest message is the model's: act on it
            content = last["content"]
            uses = [b for b in content if b["type"] == "tool_use"]
            stop = s.get("last_stop_reason")
            texts = "\n".join(b["text"] for b in content if b["type"] == "text")
            if uses:
                results, carried = [], []
                for b in uses:
                    if self.stop_flag:                 # asked to stop: leave the calls to be run again on resume
                        break
                    s["tool_calls"] += 1
                    n = s["tool_calls"]
                    if stop == "max_tokens" and b is uses[-1]:
                        text = "error: this call was cut off by the output limit; send it again, shorter if possible"
                    else:
                        t0 = time.time()
                        text = self.run_tool(b["name"], b.get("input"), n)
                        if b is uses[-1]:              # one status line per turn, after the last result
                            text += self.footer()
                        self.log(f"  tool {n} {b['name']}: {time.time() - t0:.0f} s; {text[:120].splitlines()[0] if text else ''}")
                    results.append({"type": "tool_result", "tool_use_id": b["id"], "content": text})
                    carried.append(f"- {b['name']}: {text}")
                    self.record({"kind": "tool_result", "n": n, "tool": b["name"], "tool_use_id": b["id"], "result": text})
                if len(results) < len(uses):
                    break
                if s["handover_turn"] is not None and (s["chapter_prompt_tokens"] > ROLL_HARD or s["turns"] - s["handover_turn"] > 12):
                    self.new_chapter("forced restart: the conversation was too long", "\n".join(carried))
                    continue
                extra = [{"type": "text", "text": t} for t in self.notices()]
                self.messages.append({"role": "user", "content": results + extra})
                for e in extra:
                    self.record({"kind": "runner_notice", "text": e["text"]})
                s["nudges"] = 0
                self.persist()
                continue
            if stop == "max_tokens":
                self.messages.append({"role": "user", "content": "[runner] Your reply reached the output limit. Continue where you stopped."})
            elif s.get("accepted"):
                open(os.path.join(self.out, "final_message.md"), "w", encoding="utf-8").write(texts)
                s["status"] = "finished"
                break
            elif s["handover_turn"] is not None and "HANDOVER READY" in texts:
                self.new_chapter("planned restart after a notebook update")
                continue
            else:
                s["nudges"] = s.get("nudges", 0) + 1
                if s["nudges"] > 4:
                    s["status"] = "stopped: the model ended its turn five times in a row without calling finish"
                    break
                note = ("[runner] Nobody is reading this conversation live, and the session is still open. Continue the work; "
                        "it ends when you call finish or a budget runs out." + "".join("\n" + t for t in self.notices()) + self.footer())
                self.messages.append({"role": "user", "content": note})
                self.record({"kind": "runner_notice", "text": note})
            self.persist()

    def shutdown(self):
        for jid, p in list(self.procs.items()):
            with self.lock:
                if self.state["jobs"][jid]["status"] == "running":
                    self.state["jobs"][jid]["pending_status"] = "interrupted: the session runner stopped"
            kill_tree(p)
        time.sleep(1.0)
        self.save()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir"); ap.add_argument("work_dir")
    ap.add_argument("--key-file", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--revise", default="", help="with --resume: accept a changed system prompt or tool list, record the "
                    "revision with this reason, and continue in a NEW conversation (chapter) started from the notebook")
    ap.add_argument("--system", default=os.path.join(ROOT, "prompts", "nn_system_v1.md"))
    ap.add_argument("--effort", default="high"); ap.add_argument("--max-tokens", type=int, default=64000)
    ap.add_argument("--max-usd", type=float, default=97.0); ap.add_argument("--max-turns", type=int, default=2000)
    ap.add_argument("--gpu-hours", type=float, default=48.0); ap.add_argument("--job-hours", type=float, default=4.0)
    ap.add_argument("--work-gb", type=float, default=100.0)
    a = ap.parse_args()
    global ID_MASK
    import anthropic, pandas as pd
    S = Session(a)
    os.makedirs(S.out, exist_ok=True)
    os.makedirs(S.work, exist_ok=True)
    # participant ids of all three splits -> one mask pattern from their shapes (letters kept, digits generalised)
    shapes = set()
    for sp in ("train", "validation", "test"):
        for p in pd.read_parquet(os.path.join(RAW, sp, "people.parquet"), columns=["pid"])["pid"]:
            shapes.add(re.sub(r"\d+", lambda m: r"\d{%d}" % len(m.group()), re.escape(p)))
    ID_MASK = re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(sorted(shapes)) + r")(?![A-Za-z0-9])")
    system = open(a.system, encoding="utf-8").read()
    base = {"model": MODEL, "max_tokens": a.max_tokens,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
            "tools": TOOLS, "output_config": {"effort": a.effort},
            "thinking": {"type": "adaptive", "display": "summarized"},
            "cache_control": {"type": "ephemeral", "ttl": "1h"}}
    fresh = not os.path.exists(S.state_path)
    if fresh == a.resume:
        sys.exit("state.json exists: pass --resume to continue it" if not fresh else "nothing to resume in this folder")
    subprocess.run(["systemctl", "--user", "set-property", "--runtime", SLICE, f"MemoryMax={MEM_MAX}", f"MemorySwapMax={SWAP_MAX}"], check=True)
    if fresh:
        env = {"nvidia_smi": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                                            stdout=subprocess.PIPE, text=True).stdout.strip(),
               "kernel": os.uname().release, "anthropic_sdk": anthropic.__version__,
               "nn_env_lock_sha256": sha(open(os.path.join(ROOT, "results", "nn_env_requirements.lock.txt"), "rb").read())}
        write_json(os.path.join(S.out, "session.json"), {
            "started": now(), "model": MODEL, "effort": a.effort, "max_tokens": a.max_tokens,
            "thinking": base["thinking"], "cache_ttl": "1h", "prices_usd_per_mtok": PRICE,
            "limits": {"max_usd": a.max_usd, "gpu_hours": a.gpu_hours, "job_hours": a.job_hours, "work_gb": a.work_gb,
                       "memory": MEM_MAX, "handover_tokens": ROLL_AT},
            "system_prompt_file": os.path.relpath(a.system, ROOT), "system_prompt_sha256": sha(system),
            "tools_sha256": sha(json.dumps(TOOLS, sort_keys=True)), "runner_sha256": sha(open(os.path.abspath(__file__), "rb").read()),
            "data_manifest_sha256": sha(open(os.path.join(INFO, "manifest.json"), "rb").read()),
            "id_mask_shapes": sorted(shapes), "environment": env})
        open(os.path.join(S.out, "system_prompt.md"), "w", encoding="utf-8").write(system)
        write_json(os.path.join(S.out, "tools.json"), TOOLS)
        S.state = {"status": "running", "chapter": 0, "turns": 0, "tool_calls": 0, "usd": 0.0, "gpu_seconds": 0.0, "jobs": {},
                   "handover_turn": None, "chapter_prompt_tokens": 0, "nudges": 0, "accepted": False}
        S.tr = open(os.path.join(S.out, "transcript.jsonl"), "a", encoding="utf-8")
        S.new_chapter("start")
    else:
        S.state = json.load(open(S.state_path))
        ses = json.load(open(os.path.join(S.out, "session.json")))
        cur = (ses.get("revisions") or [ses])[-1]
        changed = cur["system_prompt_sha256"] != sha(system) or cur["tools_sha256"] != sha(json.dumps(TOOLS, sort_keys=True))
        if changed and not a.revise:
            sys.exit("the system prompt or the tools differ from the session being resumed; a conversation cannot continue "
                     "after such a change. Pass --revise REASON to record the revision and continue in a new chapter")
        S.messages = json.load(open(os.path.join(S.out, f"messages_ch{S.state['chapter']:02d}.json")))
        for jid, j in S.state["jobs"].items():
            if j["status"] == "running":       # its process died with the previous runner
                j["status"], j["end"] = "interrupted: the session runner was restarted", j.get("last_seen") or j["start"]
                j["seconds"] = max(0.0, j["end"] - j["start"])
                if j["gpu"]:
                    S.state["gpu_seconds"] += j["seconds"]
        S.state["status"] = "running"
        S.tr = open(os.path.join(S.out, "transcript.jsonl"), "a", encoding="utf-8")
        S.record({"kind": "resumed"})
        if changed:
            k = len(ses.get("revisions") or []) + 1
            ses.setdefault("revisions", []).append({
                "time": now(), "reason": a.revise, "system_prompt_sha256": sha(system),
                "tools_sha256": sha(json.dumps(TOOLS, sort_keys=True)),
                "runner_sha256": sha(open(os.path.abspath(__file__), "rb").read()), "from_chapter": S.state["chapter"] + 1})
            write_json(os.path.join(S.out, "session.json"), ses)
            open(os.path.join(S.out, f"system_prompt_r{k}.md"), "w", encoding="utf-8").write(system)
            write_json(os.path.join(S.out, f"tools_r{k}.json"), TOOLS)
            S.new_chapter(f"the runner's instructions or tools were revised by the operator: {a.revise}")
        S.log(f"resumed in chapter {S.state['chapter']} at turn {S.state['turns']}, US${S.state['usd']:.2f}")

    def on_signal(signum, frame):
        S.stop_flag = True
        S.log(f"signal {signum} received: stopping after the current step")
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    client = anthropic.Anthropic(api_key=read_key(a.key_file), max_retries=3, timeout=3600.0)
    try:
        S.loop(client, base)
        if S.stop_flag and S.state["status"] == "running":
            S.state["status"] = "stopped: by signal (can be resumed)"
    except KeyboardInterrupt:
        S.state["status"] = "stopped: by signal (can be resumed)"
    except Exception as e:
        S.state["status"] = f"stopped: error {type(e).__name__}: {str(e)[:500]} (can be resumed)"
    finally:
        S.shutdown()
        S.record({"kind": "session_end", "status": S.state["status"], "usd": round(S.state["usd"], 2),
                  "gpu_hours": round(S.state["gpu_seconds"] / 3600, 3), "turns": S.state["turns"]})
        S.log(f"session ended: {S.state['status']}; turns {S.state['turns']}, tool calls {S.state['tool_calls']}, "
              f"US${S.state['usd']:.2f}, GPU {S.state['gpu_seconds'] / 3600:.2f} h, chapters {S.state['chapter']}")


if __name__ == "__main__":
    main()
