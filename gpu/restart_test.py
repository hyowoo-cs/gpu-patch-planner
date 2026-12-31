"""Measure what an eviction costs a real GPU training job.

Trains a small transformer on random tokens, saves a checkpoint, kills the process without
warning, restarts it, and times how long it takes to get back to the step where it was killed.
"""
import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import time

CKPT = "ckpt.pt"


def worker(a):
    import torch
    import torch.nn as nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def log(**k):
        print(json.dumps({"t": time.time(), **k}), flush=True)
    log(event="start")
    layer = nn.TransformerEncoderLayer(a.width, a.width // 64, 4 * a.width, batch_first=True, norm_first=True)
    m = nn.ModuleDict({"emb": nn.Embedding(8192, a.width), "body": nn.TransformerEncoder(layer, a.layers, enable_nested_tensor=False),
                       "head": nn.Linear(a.width, 8192)}).to(dev)
    opt = torch.optim.AdamW(m.parameters(), 1e-4)
    step = 0
    if os.path.exists(CKPT):
        c = torch.load(CKPT, map_location=dev)
        m.load_state_dict(c["m"])
        opt.load_state_dict(c["o"])
        step = c["step"]
        del c
        log(event="loaded", step=step)
    if a.info:
        log(event="info", params=sum(p.numel() for p in m.parameters()), torch=torch.__version__,
            gpu=torch.cuda.get_device_name() if dev == "cuda" else "none")
    while True:
        x = torch.randint(0, 8192, (a.batch, 257), device=dev)
        with torch.autocast(dev, dtype=torch.float16 if dev == "cuda" else torch.bfloat16):
            y = m["head"](m["body"](m["emb"](x[:, :-1])))
        loss = nn.functional.cross_entropy(y.float().flatten(0, 1), x[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss.item()  # wait for the GPU
        step += 1
        log(event="step", step=step)
        if step % a.every == 0:
            s = time.time()
            torch.save({"m": m.state_dict(), "o": opt.state_dict(), "step": step}, CKPT + ".tmp")
            os.replace(CKPT + ".tmp", CKPT)
            log(event="saved", step=step, seconds=time.time() - s)


def launch(args, until):
    """Start a worker and read its log until `until(event)` is true. Returns process and events."""
    p = subprocess.Popen([sys.executable, __file__, "--worker", *args], stdout=subprocess.PIPE, text=True)
    ev = []
    for line in p.stdout:
        if line.startswith("{"):
            ev.append(json.loads(line))
            if until(ev[-1]):
                return p, ev
    raise RuntimeError("the training process stopped early")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--info", action="store_true")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--every", type=int, default=60, help="steps between checkpoints")
    ap.add_argument("--trials", type=int, default=5)
    a = ap.parse_args()
    if a.worker:
        return worker(a)
    pass_on = ["--width", str(a.width), "--layers", str(a.layers), "--batch", str(a.batch), "--every", str(a.every)]
    rows, info = [], None
    for where, extra in (("just after a save", 2), ("just before the next save", a.every - 2)):
        for trial in range(a.trials):
            if os.path.exists(CKPT):
                os.remove(CKPT)
            target = a.every + extra
            p, ev = launch(pass_on + ["--info"], lambda e: e["event"] == "step" and e["step"] == target)
            info = info or next(e for e in ev if e["event"] == "info")
            save = next(e["seconds"] for e in ev if e["event"] == "saved")
            p.send_signal(signal.SIGKILL)
            p.wait()
            killed = time.time()
            p, ev = launch(pass_on, lambda e: e["event"] == "step" and e["step"] == target)
            loaded = next(e for e in ev if e["event"] == "loaded")
            assert loaded["step"] == a.every
            first = next(e for e in ev if e["event"] == "step")
            back = ev[-1]["t"]
            p.kill()
            p.wait()
            rows.append({"killed": where, "save_s": save, "restart_s": first["t"] - killed, "total_s": back - killed})
            print(f"{where}, trial {trial + 1}: restart {rows[-1]['restart_s']:.1f} s, "
                  f"back to the same step after {rows[-1]['total_s']:.1f} s", flush=True)
    out = {"gpu": info["gpu"], "params": info["params"], "torch": info["torch"], "steps_between_saves": a.every,
           "trials": rows}
    for k in ("just after a save", "just before the next save"):
        r = [x for x in rows if x["killed"] == k]
        out[k] = {c: round(statistics.median(x[c] for x in r), 2) for c in ("save_s", "restart_s", "total_s")}
    os.remove(CKPT)
    json.dump(out, open("restart_result.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "trials"}, indent=1))


if __name__ == "__main__":
    main()
