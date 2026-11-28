#!/usr/bin/env python3
"""Stage a content-bound Rowflow row for one signed matrix scope."""

import argparse
import hashlib
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(path)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_binding(directory):
    subprocess.run(["/usr/bin/sha256sum", "--check", "--status", "SOURCE.sha256"], cwd=directory, check=True)
    binding = read_json(directory / "binding.json")
    for label in ("driver", "config", "input_pins", "host_health", "corpus"):
        if digest(binding[label]) != binding[label + "_sha256"]:
            raise ValueError(f"matrix row's sealed {label} changed")
    return binding


def row_job(directory):
    binding = load_binding(directory)
    smoke = os.environ.get("FILLER_SMOKE") == "1" or os.environ.get("FILLER_DRYRUN") == "1"
    smoke_dir = directory / "out-smoke"
    capture = smoke_dir / str(time.time_ns()) if smoke else directory / "out"
    driver = load(binding["driver"], "matrix_driver")
    booked = driver.parse_cpus(os.environ["FILLER_CPUS"])
    serving = booked if smoke else driver.parse_cpus(binding["serving_cpus"])
    if not serving <= booked:
        raise ValueError("the Rowflow grant does not cover the sealed serving placement")
    os.sched_setaffinity(0, serving)
    scope = "smoke" if smoke else binding["scope"]
    argv = [sys.executable, "-I", "-B", binding["driver"], "run", f"--{scope}",
            "--config", binding["config"], "--out", str(capture), "--server", binding["server"],
            "--port", str(binding["port"])]
    for label in ("input_pins", "host_health", "corpus"):
        flag = label.replace("_", "-")
        argv += [f"--{flag}", binding[label], f"--{flag}-sha256", binding[label + "_sha256"]]
    if not smoke:
        os.execv(sys.executable, argv)

    harness = load(Path(binding["engine"]).with_name("ak_row_harness.py"), "row_harness")
    begin = time.time()
    rc = subprocess.run(argv, check=False).returncode
    result = capture / "RESULT.json"
    if rc or not result.is_file() or read_json(result).get("verdict") != "SMOKE_PASS":
        return harness.end_smoke("FAIL", 2, f"matrix driver rc={rc}; inspect {capture}", directory / "out")
    rows = [json.loads(line) for line in (capture / "capture.jsonl").read_text().splitlines()]
    rows = [row for row in rows if row["utc_start"] >= begin and row["status"] == "MEASURED"]
    if {row["arm"] for row in rows} != {"INCUMBENT", "C22"}:
        return harness.end_smoke("FAIL", 2, "fresh bounded requests from both matrix arms are required", directory / "out")
    harness.write_smoke_measure(smoke_dir, max(row["step_wall_s"] for row in rows), len(rows),
                                sum(row["load_seconds"] for row in rows), unit_name="32-token np1 request")
    return harness.end_smoke("PASS", 0, f"matrix smoke recorded {len(rows)} fresh np1 requests", directory / "out")


def stage(args):
    directory = Path(args.out).resolve()
    row_id = directory.name
    if any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_." for ch in row_id):
        raise ValueError("unsupported row identifier")
    driver_path = Path(__file__).with_name("np_ctx_depth_matrix.py").resolve()
    driver = load(driver_path, "matrix_driver")
    config = driver.load_config(args.config)
    server = next(server for server in config["servers"] if server["id"] == args.server)
    grid = config["grid"]
    length = driver.server_n_predict(server, grid["n_predict"])
    plan = driver.plan_server(server, grid["depths"], grid["nps"], length, grid["margin"])
    resolution = args.scope == "resolution-only"
    recipes = list(driver.launch_recipes(server, plan, length, grid["margin"], repeats_only=resolution,
                                        grid_only=not resolution))
    units = sum(len(launch["depths"]) for _, launch, _, _, _ in recipes)
    if not units:
        raise ValueError("the scope has no signed cells on this server")
    mask = server["placement"]["cpus"]
    gpu = server["device"] == "gpu"
    server_argv = read_json(server["argv_file"])
    threads = int(server_argv[server_argv.index("-t") + 1])
    engine = Path(args.engine).resolve(strict=True)
    harness = load(engine.with_name("ak_row_harness.py"), "row_harness")
    port, = harness.alloc_ports(row_id, 1)
    binding = {"engine": str(engine), "server": args.server, "scope": args.scope, "port": port, "serving_cpus": mask}
    for label, value in (("driver", driver_path), ("config", args.config), ("input_pins", args.input_pins),
                         ("host_health", args.host_health), ("corpus", args.corpus)):
        bound = Path(value).resolve(strict=True)
        binding[label], binding[label + "_sha256"] = str(bound), digest(bound)
    pins = read_json(binding["input_pins"])
    if (pins.get("schema") != "epyc.np_ctx_input_pins.v1" or pins.get("server") != args.server
            or pins.get("config_sha256") != binding["config_sha256"] or pins.get("argv_sha256") != digest(server["argv_file"])
            or pins.get("arm_paths") != driver.declared_input_paths(server)):
        raise ValueError("input pins do not match the staged serving recipe")
    driver.host_identity(binding["host_health"], binding["host_health_sha256"])
    driver.verify_corpus(read_json(binding["corpus"]), max(grid["nps"]), config["documents"]["min_chars"])
    directory.mkdir()
    job = directory / "job.py"
    shutil.copyfile(__file__, job)
    write_json(directory / "binding.json", binding)
    launch = directory / "launch.sh"
    stop = str(directory / "STOP")
    cmd = f"/usr/bin/python3 -I -B {shlex.quote(str(job))} --job"
    completion = f"/usr/bin/python3 -I -B {shlex.quote(str(job))} --complete"
    flags = ["--id", row_id, "--class", server["device"], "--role", "bench", "--min-window", str(args.min_window_s),
             "--port", str(port), "--cmd", cmd, "--complete-cmd", completion, "--stop", stop, "--workdir", str(directory)]
    if gpu:
        flags += ["--gpu-quiet", "exclusive"]
    launch.write_text(f"#!/bin/bash\nset -euo pipefail\ncd {shlex.quote(str(directory))}\n"
                      f"exec /bin/bash {shlex.quote(str(engine))} {shlex.join(flags)}\n")
    launch.chmod(0o755)
    files = ["binding.json", "job.py", "launch.sh"]
    (directory / "SOURCE.sha256").write_text("".join(f"{digest(directory / name)}  {name}\n" for name in files))
    smoke = shlex.quote(str(directory / "out/TERMINAL-smoke.json"))
    estimate = {
        "units": units, "provisional": True, "rebook_from": str(directory / "out-smoke/smoke_measure.json"),
        "reason": "signed serving-shape priors; retain at least the declaration and rebook from measured native progress",
    }
    decision = ("Ten four-arm balanced np4/1k blocks, 4096 tokens each stream; stop at five only on >2% A/A. "
                "Report paired 95% intervals and every unscored cell." if resolution else
                "Reconcile each signed serving shape; record capacity and unscored outcomes and require at least 75 s decode per stream.")
    spec = {"schema": "epyc.row.v3", "kind": "compute", "id": row_id, "owner": args.owner, "lane": server["device"],
            "regions": f"mi210_0,{mask}" if gpu else mask, "claim_cpus": mask, "launcher": str(launch), "ports": [port],
            "scratch_root": str(directory), "workdir": str(directory), "stop_file": stop, "resumable": True,
            "result_path": str(directory / "out/RESULT.json"), "result_format": "json", "verdict_by": "agent",
            "handoff_task": args.handoff_task, "model": args.server, "decision_rule": decision, "estimate_s": args.estimate_s,
            "min_window_s": args.min_window_s, "max_window_s": args.max_window_s, "first_progress_s": args.smoke_s,
            "declared_threads": threads, "width_justification": server["placement"]["source"], "scratch_gb": 4.0,
            "requires_quiet_host": True, "estimate_basis": estimate,
            "selftest": f"/usr/bin/python3 -I -B {shlex.quote(str(job))} --selftest",
            "generator": {"tool": Path(__file__).name, "version": "1", "driver_sha256": binding["driver_sha256"]},
            "smoke_predicate": f"/usr/bin/grep -q '\"ok\": true' {smoke} && [ \"$(/usr/bin/stat -c %Y {smoke})\" -ge \"${{FILLER_SMOKE_T0:?}}\" ]",
            "expects_created": [str(directory / "out/TERMINAL-smoke.json")],
            "keep": ["binding.json", "job.py", "launch.sh", "SOURCE.sha256", "spec.json", "out", "out-smoke"]}
    if args.shape_override:
        spec["shape_override"] = args.shape_override
    write_json(directory / "spec.json", spec)
    print(directory / "spec.json")
    return 0


def main():
    directory = Path(__file__).resolve().parent
    if sys.argv[1:] == ["--job"]:
        return row_job(directory)
    if sys.argv[1:] == ["--selftest"]:
        load_binding(directory)
        return 0
    if sys.argv[1:] == ["--complete"]:
        result = directory / "out/RESULT.json"
        return 0 if result.is_file() and read_json(result).get("terminal") else 1
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "server", "scope", "input-pins", "host-health", "corpus", "engine", "owner", "handoff-task", "out"):
        parser.add_argument(f"--{name}", required=True, **({"choices": ("grid-only", "resolution-only")} if name == "scope" else {}))
    for name in ("estimate-s", "min-window-s", "max-window-s", "smoke-s"):
        parser.add_argument(f"--{name}", required=True, type=int)
    parser.add_argument("--shape-override", help="Rowflow operator-authorized placement, recorded verbatim")
    return stage(parser.parse_args())


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f"matrix row: {exc}")
