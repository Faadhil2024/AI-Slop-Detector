"""Read-only readiness checks for the project's development profiles."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path


@dataclass(frozen=True)
class Profile:
    min_free_gib: float
    packages: tuple[str, ...] = ()
    tools: tuple[str, ...] = ("git",)
    check_gpu: bool = False


PROFILES = {
    "bootstrap": Profile(1),
    "data": Profile(3, ("datasets", "pyarrow", "numpy", "scikit-learn")),
    "train": Profile(
        5,
        ("torch", "transformers", "peft", "accelerate", "tokenizers", "safetensors", "numpy", "scikit-learn", "psutil"),
        check_gpu=True,
    ),
    "rust": Profile(8, tools=("git", "rustc", "cargo")),
}


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str
    required: bool = True


def ready(checks: list[Check]) -> bool:
    return all(check.passed for check in checks if check.required)


def run_command(command: list[str], timeout: float = 10) -> tuple[bool, str]:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except FileNotFoundError:
        return False, "executable not found"
    except subprocess.TimeoutExpired:
        return False, f"timed out after {timeout:g}s"
    except OSError as exc:
        return False, str(exc)
    output = (result.stdout or result.stderr).strip()
    return result.returncode == 0, output or f"exit code {result.returncode}"


def package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def disk_check(free_bytes: int, minimum_gib: float) -> Check:
    free_gib = free_bytes / 1024**3
    return Check("storage", free_gib >= minimum_gib, f"{free_gib:.2f} GiB free; minimum {minimum_gib:g} GiB")


def python_check(version: tuple[int, ...]) -> Check:
    supported = version[:2] >= (3, 10)
    return Check("python", supported, f"{'.'.join(map(str, version[:3]))}; requires Python 3.10+")


_GPU_PROBE = """
import json
import torch
device = 'cuda' if torch.cuda.is_available() else 'cpu'
x = torch.ones((64, 64), device=device)
result = float((x @ x)[0, 0].item())
if result != 64.0:
    raise RuntimeError(f'Unexpected matrix product: {result}')
out = {'torch': torch.__version__, 'cuda': torch.version.cuda, 'device': device, 'result': result}
if device == 'cuda':
    free, total = torch.cuda.mem_get_info()
    out.update(gpu=torch.cuda.get_device_name(0), free_mib=round(free/1024**2), total_mib=round(total/1024**2))
print(json.dumps(out))
"""


def accelerator_check(allow_cpu: bool) -> Check:
    ok, output = run_command([sys.executable, "-B", "-c", _GPU_PROBE], timeout=60)
    if not ok:
        return Check("accelerator", False, output)
    try:
        result = json.loads(output.splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return Check("accelerator", False, "could not parse the smoke-test result")
    if result.get("device") == "cuda":
        detail = (
            f"{result['gpu']}; torch {result['torch']}; CUDA {result['cuda']}; "
            f"{result['free_mib']}/{result['total_mib']} MiB free; matrix product={result['result']}"
        )
        return Check("accelerator", True, detail)
    return Check(
        "accelerator",
        allow_cpu,
        f"CPU matrix product={result.get('result')}; CUDA unavailable; "
        + ("CPU fallback explicitly allowed" if allow_cpu else "GPU required (or pass --allow-cpu)"),
    )


def network_checks() -> list[Check]:
    # A separate process bounds DNS and HTTPS time even when the OS resolver stalls.
    probe = "import sys, urllib.request; print(urllib.request.urlopen(sys.argv[1], timeout=5).status)"
    checks = []
    for host in ("github.com", "huggingface.co", "pypi.org"):
        passed, detail = run_command([sys.executable, "-B", "-c", probe, f"https://{host}"], timeout=8)
        checks.append(Check(f"network:{host}", passed, detail, required=False))
    return checks


def inspect_environment(profile: Profile, root: Path, allow_cpu: bool, check_network: bool) -> list[Check]:
    checks = [python_check(sys.version_info), disk_check(shutil.disk_usage(root).free, profile.min_free_gib)]
    for tool in profile.tools:
        passed, detail = run_command([tool, "--version"])
        checks.append(Check(tool, passed, detail))
    for package in profile.packages:
        version = package_version(package)
        checks.append(Check(package, version is not None, version or "not installed"))
    if profile.check_gpu:
        checks.append(accelerator_check(allow_cpu))
    if check_network:
        checks.extend(network_checks())
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="bootstrap")
    parser.add_argument("--allow-cpu", action="store_true", help="allow CPU fallback for the training profile")
    parser.add_argument("--check-network", action="store_true", help="probe external hosts without downloading data")
    parser.add_argument("--json", action="store_true", help="produce a machine-readable report")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[1]
    checks = inspect_environment(PROFILES[args.profile], root, args.allow_cpu, args.check_network)
    passed = ready(checks)
    if args.json:
        print(json.dumps({"profile": args.profile, "platform": platform.system(), "ready": passed,
                          "checks": [asdict(check) for check in checks]}, indent=2))
    else:
        print(f"AI Slop Detector environment: {args.profile} ({platform.system()})")
        for check in checks:
            status = "PASS" if check.passed else ("FAIL" if check.required else "WARN")
            print(f"[{status}] {check.name}: {check.detail}")
        print("READY" if passed else "BLOCKED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
