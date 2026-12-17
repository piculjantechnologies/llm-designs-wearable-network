#!/usr/bin/env python3
"""Freeze the accepted deliverable of the neural-network session and run it ONCE on the test participants.

Steps:
  1. Read the last passed acceptance record of the session (acceptance_NN.json with final_call true) and check that
     every file of WORK/final still has the SHA-256 recorded when the model's finish call was accepted. Any change
     after acceptance stops the script.
  2. Copy WORK/final to OUT_DIR/frozen_final (read-only copy) and write FREEZE.json (hashes, validation score, time).
  3. Refuse to continue if OUT_DIR/test/pred_test.csv already exists (the test set is scored once).
  4. Run frozen_final/predict.py in the strict sandbox: it sees only the test split's minutes.f32, days.parquet and
     people.parquet, the frozen folder read-only, and an output folder. No labels exist in that sandbox.
Scoring is a separate step: src/score_predictions.py BUNDLE OUT_DIR/test/pred_test.csv test --name fable_nn
Prints aggregates only.

Usage: .venv/bin/python -I src/nn_test_predict.py OUT_DIR WORK_DIR [--freeze-only]
"""
import glob, json, os, shutil, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nn_agent as A

if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    out, work = os.path.abspath(args[0]), os.path.abspath(args[1])
    state = json.load(open(os.path.join(out, "state.json")))
    if not state.get("accepted"):
        sys.exit("the session has no accepted deliverable")
    recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(out, "acceptance_[0-9][0-9].json")))]
    recs = [r for r in recs if r.get("passed") and r.get("final_call")]
    if not recs:
        sys.exit("no passed acceptance record of a finish call")
    rec = recs[-1]
    fdir = os.path.join(work, "final")
    now_hash = {os.path.relpath(os.path.join(dp, f), fdir): A.file_sha(os.path.join(dp, f))
                for dp, _, fs in os.walk(fdir) for f in sorted(fs)}
    extra = {k for k in now_hash if "__pycache__" in k or k.endswith(".pyc")}
    now_cmp = {k: v for k, v in now_hash.items() if k not in extra}
    acc_cmp = {k: v for k, v in rec["final_sha256"].items() if "__pycache__" not in k and not k.endswith(".pyc")}
    if now_cmp != acc_cmp:
        changed = sorted(k for k in set(now_cmp) | set(acc_cmp) if now_cmp.get(k) != acc_cmp.get(k))
        sys.exit(f"/work/final changed after acceptance ({len(changed)} files, e.g. {changed[:5]}); not freezing")
    frozen = os.path.join(out, "frozen_final")
    if not os.path.exists(frozen):
        shutil.copytree(fdir, frozen, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        json.dump({"frozen": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "acceptance_run": rec["run"],
                   "validation_skill_pct": rec["score"]["overall_skill_pct"],
                   "validation_domain_skill_pct": rec["score"]["domain_skill_pct"], "files_sha256": acc_cmp,
                   "session": {k: state[k] for k in ("turns", "tool_calls", "usd", "gpu_seconds", "chapter", "status")}},
                  open(os.path.join(out, "FREEZE.json"), "w"), indent=1)
        for dp, ds, fs in os.walk(frozen):
            for f in fs:
                os.chmod(os.path.join(dp, f), 0o444)
        print(f"frozen: {len(acc_cmp)} files copied to {frozen}; validation skill {rec['score']['overall_skill_pct']:+.2f}%")
    else:
        fz = json.load(open(os.path.join(out, "FREEZE.json")))
        if fz["files_sha256"] != acc_cmp:
            sys.exit("an earlier freeze exists and differs from the accepted deliverable")
        print("already frozen; hashes match")
    if "--freeze-only" in sys.argv:
        sys.exit(0)
    tdir = os.path.join(out, "test")
    if os.path.exists(os.path.join(tdir, "pred_test.csv")):
        sys.exit("test predictions already exist; the test set is scored once")
    os.makedirs(tdir, exist_ok=True)
    test = os.path.join(A.RAW, "test")
    mounts = [("--ro-bind", os.path.join(test, f), f"/data/test/{f}") for f in ("minutes.f32", "days.parquet", "people.parquet")]
    mounts += [("--ro-bind", frozen, "/work/final"), ("--bind", tdir, "/out")]
    subprocess.run(["systemctl", "--user", "set-property", "--runtime", A.SLICE, f"MemoryMax={A.MEM_MAX}",
                    f"MemorySwapMax={A.SWAP_MAX}"], check=True)
    cmd = "python /work/final/predict.py --data /data/test --out /out/pred_test.csv"
    t0 = time.time()
    with open(os.path.join(tdir, "log.txt"), "wb") as f:
        rc = subprocess.run(A.sandbox_cmd(f"fablenn-test-{os.getpid()}", cmd, True, mounts, cwd="/work/final", home="/tmp"),
                            stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=4 * 3600).returncode
    secs = time.time() - t0
    ok = rc == 0 and os.path.exists(os.path.join(tdir, "pred_test.csv"))
    n = sum(1 for _ in open(os.path.join(tdir, "pred_test.csv"))) - 1 if ok else 0
    json.dump({"exit": rc, "seconds": round(secs), "rows": n, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
              open(os.path.join(tdir, "run.json"), "w"), indent=1)
    print(f"test prediction: exit {rc}, {secs:.0f} s, {n:,} participants written to {tdir}/pred_test.csv")
