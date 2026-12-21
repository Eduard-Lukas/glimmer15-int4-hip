#!/usr/bin/env python3
"""Logit gate for the Glimmer 15 HIP port.

Runs fixed greedy prompts through `glimmer_runner --serve-stdio` with the
runner's GLIMMER_STDIO_LOGITS diagnostic (one 202048-wide FP32 first-token
logit vector per request), stores a baseline and compares later runs against
it. A kernel/config change passes when the top-1 token is unchanged and the
logit vector stays within tight tolerances; token streams must also match.

Usage:
  python3 tests/logit_gate.py record --runner build/glimmer_runner \
      --model /path/to/MODEL_ROOT \
      --baseline tests/baselines/logit_gate_v2.npz
  python3 tests/logit_gate.py check  --runner ... --model ... \
      --baseline tests/baselines/logit_gate_v2.npz
  python3 tests/logit_gate.py selftest

Options: --max-tokens N (default 8), --capacity N (default 2048),
--gpus N (default 1), --topk K (default 16), --tol-top F (default 2e-4),
--tol-all F (default 5e-3), --prompt TEXT (repeatable, replaces defaults),
--ids "1,2,3" (raw token ids for one prompt), --keep-logits PATH.
No GPU is touched in selftest.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

VOCAB = 202048
DEFAULT_PROMPTS = [
    "The capital of France is",
    "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
    "What is 37 times 19? Answer in digits only.",
]


def encode_prompts(args):
    """Return list of {"text":..., "ids":[...]} for the requested prompts."""
    prompts = []
    if args.ids:
        ids = [int(x) for x in args.ids.replace(" ", "").split(",") if x]
        prompts.append({"text": "", "ids": ids})
    texts = args.prompt if args.prompt else ([] if args.ids else DEFAULT_PROMPTS)
    if texts:
        try:
            from tokenizers import Tokenizer
        except ImportError as e:  # pragma: no cover - environment guard
            raise SystemExit("tokenizers is required for text prompts: %s" % e)
        tok_path = os.path.join(args.model, "packed-int4", "tokenizer.json")
        tok = Tokenizer.from_file(tok_path)
        for t in texts:
            prompts.append({"text": t, "ids": list(tok.encode(t).ids)})
    return prompts


def runner_env(logits_path, extra=None):
    env = dict(os.environ)
    env["GLIMMER_STDIO_LOGITS"] = logits_path
    env.pop("GLIMMER_TEACHER", None)
    env.pop("GLIMMER_AUDIT", None)
    if extra:
        env.update(extra)
    return env


class Runner:
    def __init__(self, binary, model, gpus, capacity, logits_path, stderr_path):
        self.logits_path = logits_path
        if os.path.exists(logits_path):
            os.remove(logits_path)
        self.stderr = open(stderr_path, "w")
        self.proc = subprocess.Popen(
            [binary, model, "--serve-stdio", "--gpus", str(gpus),
             "--capacity", str(capacity)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr,
            text=True, bufsize=1, env=runner_env(logits_path),
        )
        self.logits = None
        self.offset = 0

    def _fail(self, msg):
        tail = ""
        try:
            with open(self.stderr.name) as f:
                tail = "".join(f.readlines()[-20:])
        except OSError:
            pass
        raise RuntimeError("%s\n--- runner stderr tail ---\n%s" % (msg, tail))

    def wait_ready(self, timeout=300):
        deadline = time.time() + timeout
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                self._fail("runner exited before ready")
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("ready"):
                self.capacity = msg.get("capacity")
                return msg
        self._fail("timeout waiting for ready")

    def request(self, ids, max_tokens):
        payload = {"ids": ids, "max_tokens": max_tokens, "reuse": False}
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            self._fail("runner died on request")
        msg = json.loads(line)
        if "error" in msg:
            raise RuntimeError("runner rejected request: %s" % msg["error"])
        rec = self.read_logits()
        return msg, rec

    def read_logits(self):
        import numpy as np
        if self.logits is None:
            self.logits = open(self.logits_path, "rb")
        self.logits.seek(self.offset)
        buf = self.logits.read(VOCAB * 4)
        if len(buf) != VOCAB * 4:
            self._fail("short logit record: %d bytes" % len(buf))
        self.offset += VOCAB * 4
        return np.frombuffer(buf, dtype="<f4").copy()

    def close(self):
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.wait(timeout=60)
        except Exception:
            self.proc.kill()
        finally:
            if self.logits:
                self.logits.close()
            self.stderr.close()


def compare_pair(ref, got, topk, tol_top, tol_all):
    """Compare two first-token logit vectors. Returns (ok, metrics)."""
    import numpy as np
    m = {}
    if ref.shape != got.shape:
        return False, {"error": "shape %s vs %s" % (ref.shape, got.shape)}
    finite = bool(np.isfinite(got).all())
    m["finite"] = finite
    m["max_abs"] = float(np.max(np.abs(ref.astype(np.float64) - got.astype(np.float64))))
    denom = float(np.linalg.norm(ref) * np.linalg.norm(got))
    m["cosine"] = float(np.dot(ref.astype(np.float64), got.astype(np.float64)) / denom) if denom else 1.0
    ref_top = np.argpartition(-ref, topk)[:topk]
    ref_top = ref_top[np.argsort(-ref[ref_top], kind="stable")]
    got_top = np.argpartition(-got, topk)[:topk]
    got_top = got_top[np.argsort(-got[got_top], kind="stable")]
    m["argmax_ref"] = int(np.argmax(ref))
    m["argmax_got"] = int(np.argmax(got))
    m["team_max_abs"] = float(np.max(np.abs(ref[ref_top] - got[ref_top])))
    m["team_max_abs_got"] = float(np.max(np.abs(got[got_top] - ref[got_top])))
    m["topk_overlap"] = int(len(set(map(int, ref_top)) & set(map(int, got_top))))
    ok = (finite and m["argmax_ref"] == m["argmax_got"]
          and m["team_max_abs"] <= tol_top and m["team_max_abs_got"] <= tol_top
          and m["max_abs"] <= tol_all)
    return ok, m


def run_prompts(args, logits_path, stderr_path):
    prompts = encode_prompts(args)
    import numpy as np
    runner = Runner(args.runner, args.model, args.gpus, args.capacity,
                    logits_path, stderr_path)
    results = []
    try:
        ready = runner.wait_ready()
        print("runner ready: capacity=%s gpus=%d" % (ready.get("capacity"), args.gpus))
        for i, p in enumerate(prompts):
            t0 = time.time()
            msg, rec = runner.request(p["ids"], args.max_tokens)
            dt = time.time() - t0
            results.append({"prompt": p, "reply": msg, "logits": rec})
            print("prompt %d: %d ids -> %d gen ids in %.2fs (%.1f tok/s)%s" % (
                i, len(p["ids"]), len(msg.get("ids", [])), dt,
                msg.get("tok_s", 0.0),
                "" if not p["text"] else "  %r" % p["text"][:60]))
    finally:
        runner.close()
    return prompts, results


def cmd_record(args):
    import numpy as np
    if not args.baseline:
        raise SystemExit("--baseline FILE required for record")
    fd, logits_path = tempfile.mkstemp(prefix="glimmer_logits_", suffix=".bin")
    os.close(fd)
    os.remove(logits_path)
    stderr_path = logits_path + ".err"
    try:
        prompts, results = run_prompts(args, logits_path, stderr_path)
        out = {}
        meta = {
            "format": 1,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "vocab": VOCAB,
            "max_tokens": args.max_tokens,
            "gpus": args.gpus,
            "capacity": args.capacity,
            "runner": os.path.abspath(args.runner),
            "model": os.path.abspath(args.model),
            "prompts": prompts,
            "gen_ids": [r["reply"]["ids"] for r in results],
        }
        out["meta"] = json.dumps(meta)
        for i, r in enumerate(results):
            out["logits_%d" % i] = r["logits"]
            out["gen_%d" % i] = np.asarray(r["reply"]["ids"], dtype=np.int64)
        os.makedirs(os.path.dirname(os.path.abspath(args.baseline)), exist_ok=True)
        np.savez_compressed(args.baseline, **out)
        with open(args.baseline, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()[:16]
        print("wrote %s (%d prompts, sha256:%s)" % (args.baseline, len(results), digest))
    finally:
        for p in (logits_path, stderr_path):
            if os.path.exists(p):
                os.remove(p)


def cmd_check(args):
    import numpy as np
    if not args.baseline or not os.path.exists(args.baseline):
        raise SystemExit("--baseline FILE required for check")
    ref = np.load(args.baseline, allow_pickle=False)
    meta = json.loads(str(ref["meta"]))
    if meta.get("max_tokens") != args.max_tokens:
        raise SystemExit("max_tokens mismatch: baseline %s, requested %s"
                         % (meta.get("max_tokens"), args.max_tokens))
    # Rebuild prompts from the baseline for exact reproducibility.
    ref_prompts = meta["prompts"]
    fd, logits_path = tempfile.mkstemp(prefix="glimmer_logits_", suffix=".bin")
    os.close(fd)
    os.remove(logits_path)
    stderr_path = logits_path + ".err"
    failures = 0
    try:
        runner = Runner(args.runner, args.model, args.gpus, args.capacity,
                        logits_path, stderr_path)
        try:
            runner.wait_ready()
            for i, p in enumerate(ref_prompts):
                msg, rec = runner.request(p["ids"], args.max_tokens)
                ref_logits = ref["logits_%d" % i]
                ref_gen = ref["gen_%d" % i].tolist()
                got_gen = msg.get("ids", [])
                ok_l, m = compare_pair(ref_logits, rec, args.topk,
                                       args.tol_top, args.tol_all)
                ok_t = ref_gen == got_gen
                first_diff = next((k for k in range(min(len(ref_gen), len(got_gen)))
                                   if ref_gen[k] != got_gen[k]), None)
                status = "PASS" if (ok_l and ok_t) else "FAIL"
                failures += 0 if status == "PASS" else 1
                print("%s prompt%d %r" % (status, i, p.get("text", "<ids>")[:50]))
                print("   logits: max_abs=%.3g top%d=%.3g/%.3g argmax=%d/%d overlap=%d/%d cos=%.9f finite=%s"
                      % (m["max_abs"], args.topk, m["team_max_abs"],
                         m["team_max_abs_got"], m["argmax_ref"], m["argmax_got"],
                         m["topk_overlap"], args.topk, m["cosine"], m["finite"]))
                print("   tokens: %s (%d/%d)%s" % (
                    "equal" if ok_t else "DIFFER", len(got_gen), len(ref_gen),
                    "" if ok_t else " first_diff=%s" % first_diff))
        finally:
            runner.close()
    finally:
        for p in (logits_path, stderr_path):
            if os.path.exists(p):
                os.remove(p)
    print("logit gate: %d/%d prompts passed" % (len(ref_prompts) - failures, len(ref_prompts)))
    return 0 if failures == 0 else 1


def cmd_selftest(_args):
    import numpy as np
    rng = np.random.default_rng(7)
    base = rng.standard_normal(VOCAB).astype(np.float32)
    base[1500] += 5.0
    ok, m = compare_pair(base, base.copy(), 16, 1e-6, 1e-6)
    assert ok, m
    noisy = base + 1e-5 * rng.standard_normal(VOCAB).astype(np.float32)
    ok, m = compare_pair(base, noisy, 16, 2e-4, 5e-3)
    assert ok, m
    perturbed = base.copy()
    perturbed[1500] -= 1.0
    ok, m = compare_pair(base, perturbed, 16, 2e-4, 5e-3)
    assert not ok, m
    swapped = base.copy()
    swapped[42] = base[1500] + 0.5
    ok, m = compare_pair(base, swapped, 16, 0.1, 10.0)
    assert not ok, m  # argmax changed
    nan = base.copy()
    nan[3] = np.nan
    ok, _ = compare_pair(base, nan, 16, 1.0, 1.0)
    assert not ok
    print("logit_gate selftest: PASS")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["record", "check", "selftest"])
    p.add_argument("--runner", default="build/glimmer_runner")
    p.add_argument("--model", default=os.path.expanduser(
        os.environ.get("GLIMMER_MODEL_ROOT", "~/models/Muse-Glimmer-1.5-30B-INT4")))
    p.add_argument("--baseline")
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--capacity", type=int, default=2048)
    p.add_argument("--max-tokens", type=int, default=8)
    p.add_argument("--topk", type=int, default=16)
    p.add_argument("--tol-top", type=float, default=2e-4)
    p.add_argument("--tol-all", type=float, default=5e-3)
    p.add_argument("--prompt", action="append", default=None)
    p.add_argument("--ids", default=None)
    args = p.parse_args(argv)
    if args.mode == "record":
        cmd_record(args)
    elif args.mode == "check":
        return cmd_check(args)
    else:
        return cmd_selftest(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
