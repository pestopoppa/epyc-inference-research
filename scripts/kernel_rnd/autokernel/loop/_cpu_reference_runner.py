"""Build ggml reference probes and prepare their separate launch environment."""
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Mapping


def libraries(lib_dir: Path) -> tuple[Path, ...]:
    return tuple(lib_dir / name for name in ("libggml.so", "libggml-base.so", "libggml-cpu.so"))


def sources(source_root: Path, probe: Path) -> tuple[Path, Path]:
    return source_root / "ggml/include/ggml.h", probe


def missing_inputs(*paths: Path) -> list[str]:
    return [str(path) for path in paths if not path.is_file()]


def probe_env(lib_dir: Path, launch_env: Mapping[str, str] | None) -> dict[str, str]:
    env = dict(os.environ if launch_env is None else launch_env)
    previous = env.get("LD_LIBRARY_PATH")
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{previous}" if previous else str(lib_dir)
    return env


def compile_probe(source_root: Path, lib_dir: Path, probe: Path, binary: Path, *,
                  extra_libs: tuple[str, ...] = (), timeout: int = 120,
                  runner=None) -> subprocess.CompletedProcess:
    command = ["c++", "-std=c++17", "-O2", "-I", str(source_root / "ggml/include"),
               str(probe), "-L", str(lib_dir), "-Wl,-rpath," + str(lib_dir),
               "-lggml-cpu", "-lggml-base", "-lggml", *extra_libs, "-o", str(binary)]
    # Compile with the loop's toolchain PATH. Candidate launch envs may omit PATH.
    run = subprocess.run if runner is None else runner
    return run(command, capture_output=True, text=True, timeout=timeout, env=dict(os.environ))


def run_cpp_probe_suite(build_dir: Path, source_root: Path, *, probe: Path,
                        temp_prefix: str, binary_name: str, label: str,
                        cases, argv_for, evaluate, result_cls,
                        launch_env: Mapping[str, str] | None = None,
                        topology_prefix: tuple[str, ...] = ()):
    """Compile a C++ reference probe against `build_dir` once and evaluate every case."""
    build_dir, source_root = Path(build_dir), Path(source_root)
    lib_dir = build_dir / "bin"
    missing = missing_inputs(*libraries(lib_dir), *sources(source_root, probe))
    if missing:
        return None, result_cls("unavailable", "candidate ggml library/header or probe missing",
                                ", ".join(missing))
    env = probe_env(lib_dir, launch_env)
    metrics = []
    try:
        with tempfile.TemporaryDirectory(prefix=temp_prefix) as temp:
            binary = Path(temp) / binary_name
            built = compile_probe(source_root, lib_dir, probe, binary)
            if built.returncode:
                return None, result_cls("unavailable", f"{label} probe compile failed",
                                        built.stderr[-2000:])
            for case in cases:
                run = subprocess.run([*topology_prefix, *argv_for(binary, case)],
                                     capture_output=True, text=True, timeout=120, env=env)
                if run.returncode:
                    return None, result_cls("unavailable", f"{case.name} probe did not complete",
                                            f"exit={run.returncode}; {run.stderr[-1800:]}")
                try:
                    result = evaluate(case, run.stdout)
                except (ValueError, KeyError, OverflowError, StopIteration) as exc:
                    return None, result_cls("unavailable", f"{case.name} probe output invalid",
                                            str(exc))
                if result.status != "pass":
                    return None, result
                metrics.append(result.detail)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, result_cls("unavailable", f"{label} probe infrastructure fault", str(exc))
    return metrics, None
