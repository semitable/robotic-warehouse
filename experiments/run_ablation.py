"""Leave-one-out ablation of the tuned two-drone DQN (barrier-two-goals, K = 3).

Trains every configuration below with seeds 42, 43 and 44, a few runs in
parallel, then evaluates every final and best model on seeds 100000-100099
and writes runs/ablation/report.md. Finished runs are skipped, so the script
can be restarted after an interruption; a run that was cut off is restarted
from scratch.

    caffeinate -i .venv/bin/python experiments/run_ablation.py --parallel 6
    .venv/bin/python experiments/run_ablation.py --report-only
    .venv/bin/python experiments/run_ablation.py --status
"""

import argparse
import glob
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "ablation"
PYTHON = str(ROOT / ".venv" / "bin" / "python")
SEEDS = (42, 43, 44)

# The tuned two-drone settings; each ablation changes one entry.
TUNED = {
    "--net-arch": ["256", "256"],
    "--double-dqn": True,
    "--learning-rate": ["2.5e-4"],
    "--lr-schedule": ["linear"],
    "--batch-size": ["128"],
    "--target-update-interval": ["2000"],
    "--learning-starts": ["20000"],
    "--exploration-fraction": ["0.15"],
    "--action-masking": True,
    "--request-features": True,
    "--action-mode": ["compass"],
}
DEFAULTS = {
    "--net-arch": ["64", "64"],
    "--double-dqn": False,
    "--learning-rate": ["1e-4"],
    "--lr-schedule": ["constant"],
    "--batch-size": ["32"],
    "--target-update-interval": ["10000"],
    "--learning-starts": ["100"],
    "--exploration-fraction": ["0.02"],
}
ABLATIONS = {
    "A0-all-defaults": DEFAULTS,
    "A1-net-64x64": {"--net-arch": ["64", "64"]},
    "A2-no-double-dqn": {"--double-dqn": False},
    "A3-target-update-10000": {"--target-update-interval": ["10000"]},
    "A4-constant-lr-1e-4": {"--learning-rate": ["1e-4"], "--lr-schedule": ["constant"]},
    "A5-batch-32": {"--batch-size": ["32"]},
    "A6-exploration-2pct": {"--exploration-fraction": ["0.02"], "--learning-starts": ["100"]},
    "B1-no-action-masking": {"--action-masking": False},
    "B2-no-request-features": {"--request-features": False},
    "B3-rotation-actions": {"--action-mode": ["rotation"]},
}
# The unchanged tuned configuration was already trained with the same seeds.
TUNED_RUNS = "two-drone-barrier-k3-tuned-s{seed}"


def command(name, seed):
    options = {**TUNED, **ABLATIONS[name]}
    args = [PYTHON, "train.py", "train", "--layout", "barrier-two-goals", "--drones", "2",
            "--request-pool", "1", "2", "3", "4", "5", "--action-cost-mode", "uniform",
            "--start-mode", "random", "--target-deliveries", "3", "--max-steps", "500",
            "--total-timesteps", "1000000", "--seed", str(seed), "--eval-freq", "10000",
            "--output-dir", str(run_dir(name, seed))]
    for flag, value in options.items():
        if value is True:
            args.append(flag)
        elif value:
            args += [flag, *value]
    return args


def run_dir(name, seed):
    return OUT / f"{name}-s{seed}"


def train_all(parallel):
    queue = []
    for name in ABLATIONS:
        for seed in SEEDS:
            directory = run_dir(name, seed)
            if (directory / "final_model.zip").exists():
                continue
            if directory.exists():
                shutil.rmtree(directory)  # interrupted run: start again
            queue.append((name, seed))
    print(f"{len(queue)} runs to train, {parallel} at a time", flush=True)
    running = []
    while queue or running:
        while queue and len(running) < parallel:
            name, seed = queue.pop(0)
            log = open(OUT / f"{name}-s{seed}.log", "w")
            running.append((name, seed, log, subprocess.Popen(
                command(name, seed), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)))
            print(f"{time.strftime('%H:%M')} started {name} seed {seed}", flush=True)
        time.sleep(15)
        for item in list(running):
            name, seed, log, process = item
            if process.poll() is not None:
                log.close()
                running.remove(item)
                status = "done" if process.returncode == 0 else f"FAILED ({process.returncode})"
                print(f"{time.strftime('%H:%M')} {status}: {name} seed {seed}", flush=True)


def evaluate(directory, model):
    output = subprocess.run(
        [PYTHON, "train.py", "evaluate", str(directory), "--model", model,
         "--episodes", "100", "--seed", "100000", "--summary"],
        cwd=ROOT, capture_output=True, text=True, check=True).stdout
    # "100 episodes: success 100% (100/100), mean deliveries 3.00, mean steps ... 17.5"
    line = output.splitlines()[0]
    successes = int(line.split("(")[1].split("/")[0])
    deliveries = float(line.split("mean deliveries ")[1].split(",")[0])
    steps = line.rsplit(" ", 1)[1]
    return successes, deliveries, None if steps == "n/a" else float(steps)


def learning_curve(directory):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    events = EventAccumulator(max(glob.glob(str(directory / "tensorboard" / "*" / "events*"))))
    events.Reload()
    curve = [(e.step, e.value) for e in events.Scalars("evaluation/success")]
    first = next((step for step, value in curve if value == 1.0), None)
    after = [value for step, value in curve if first is not None and step >= first]
    return first, (sum(v == 1.0 for v in after) / len(after)) if after else None


def report():
    rows = [("Tuned (reference)", [ROOT / "runs" / TUNED_RUNS.format(seed=s) for s in SEEDS])]
    rows += [(name, [run_dir(name, s) for s in SEEDS]) for name in ABLATIONS]
    lines = ["# Two-drone DQN ablation (barrier-two-goals, K = 3)", "",
             "Leave-one-out from the tuned settings, seeds 42/43/44, 1,000,000 steps. "
             "Success: final models on seeds 100000–100099 (100 episodes per seed). "
             "First 100%: training step of the first checkpoint evaluation (20 episodes) with "
             "100% success. Stable: share of later checkpoint evaluations that stayed at 100%.", "",
             "| Configuration | Final success | Final mean deliveries | Steps of successes | "
             "Best-model success | First 100% (k steps, per seed) | Stable after first 100% |",
             "|---|---:|---:|---:|---:|---|---:|"]
    data = {}
    for name, directories in rows:
        if not all((d / "final_model.zip").exists() for d in directories):
            lines.append(f"| {name} | not finished | | | | | |")
            continue
        final = [evaluate(d, "final") for d in directories]
        best = [evaluate(d, "best") for d in directories]
        curves = [learning_curve(d) for d in directories]
        steps = [s for _, _, s in final if s is not None]
        stable = [s for _, s in curves if s is not None]
        data[name] = {"final": final, "best": best, "curves": curves}
        mean_steps = f"{sum(steps) / len(steps):.1f}" if steps else "n/a"
        firsts = ", ".join("never" if f is None else f"{f // 1000}" for f, _ in curves)
        stability = f"{sum(stable) / len(stable):.0%}" if stable else "n/a"
        lines.append(f"| {name} | {sum(s for s, _, _ in final)}/300 | "
                     f"{sum(d for _, d, _ in final) / 3:.2f} | {mean_steps} | "
                     f"{sum(s for s, _, _ in best)}/300 | {firsts} | {stability} |")
        print(lines[-1], flush=True)
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "report.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT / 'report.md'}", flush=True)


def status():
    """One line per run: training step and the latest checkpoint evaluation."""
    finished = 0
    for name in ABLATIONS:
        for seed in SEEDS:
            log = OUT / f"{name}-s{seed}.log"
            if (run_dir(name, seed) / "final_model.zip").exists():
                finished += 1
                state = "finished"
            elif not log.exists():
                state = "waiting"
            else:
                lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
                steps = [l.split("|")[2].strip() for l in lines if "total_timesteps" in l]
                evals = [l.split(": ", 1)[1] for l in lines if l.startswith("evaluation at")]
                state = (f"{int(steps[-1]) // 1000 if steps else 0}k / 1000k steps"
                         + (f", last evaluation: {evals[-1]}" if evals else ""))
            print(f"{name + '-s' + str(seed):<30} {state}")
    print(f"{finished}/{len(ABLATIONS) * len(SEEDS)} runs finished")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parallel", type=int, default=6)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print the training commands")
    parser.add_argument("--status", action="store_true", help="show the progress of every run")
    args = parser.parse_args()
    if args.status:
        return status()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        for name in ABLATIONS:
            print(" ".join(command(name, SEEDS[0])[1:]))
        return
    if not args.report_only:
        train_all(args.parallel)
    report()


if __name__ == "__main__":
    sys.exit(main())
