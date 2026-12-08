#!/usr/bin/env python3
"""Prepare a machine to train the AI: game client sources, npm packages, resources, env bundle.

This is the reduced setup of the KartSim kart-train package, cut down to what
the training stack needs (no panel, no external workers).

  python scripts/setup_env.py                 do everything
  python scripts/setup_env.py --check         only report what is missing
  python scripts/setup_env.py --skip-resources
                                              reuse webclone/site (4.5 GB) from another checkout

Layout after a successful run:

  webclone/KartSim-src/client/    game client sources at the pinned commit
  webclone/site/                  game resources (4.5 GB)
  webclone/KartSim-src/client/env-server.mjs   bundled training environment

Python packages (numpy, torch) are not installed here: create a virtualenv
first, `pip install -r requirements.txt`, and run this script with that Python.
Node.js 22+ and npm are required.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "webclone"
SRC = WEB / "KartSim-src"
CLIENT = SRC / "client"
CACHE = ROOT / ".cache"
SITE = WEB / "site"
MANIFEST = WEB / "probe2" / "___p3553_resources.json"
CHECK = "--check" in sys.argv
SKIP_RESOURCES = "--skip-resources" in sys.argv

sys.path.insert(0, str(WEB))
import upstream_src  # noqa: E402

# Files the bundles expect next to the client sources; nothing copies them there by itself.
PLACED = {
    "esbuild-bench.mjs": WEB / "bench" / "esbuild-bench.mjs",
    "practiceV1-param.xml": WEB / "evidence" / "practiceV1-param.xml",
    "result_r01.ksv": WEB / "evidence" / "result_r01.ksv",
}

PROBLEMS: list[str] = []


def say(mark: str, text: str) -> None:
    print(f"[{mark}] {text}", flush=True)


def problem(text: str) -> bool:
    PROBLEMS.append(text)
    say("missing", text)
    return False


def quiet(command: list[str], cwd: Path | None = None) -> tuple[int, str]:
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True,
                            encoding="utf-8", errors="replace")
    return result.returncode, (result.stdout + result.stderr).strip()


def shown(command: list[str], cwd: Path | None = None) -> bool:
    say("do", " ".join(str(part) for part in command))
    return subprocess.run(command, cwd=cwd).returncode == 0


def tools() -> bool:
    ok = True
    if sys.version_info < (3, 10):
        ok = problem(f"Python too old ({sys.version.split()[0]}); install Python 3.11 or newer")
    else:
        say("ok", f"Python {sys.version.split()[0]}")
    for name, hint in {"node": "Node.js 22+ (nodejs.org)", "npm": "npm, installed with Node.js"}.items():
        found = shutil.which(name)
        if not found:
            ok = problem(f"missing {hint}")
            continue
        code, out = quiet([found, "--version"])
        say("ok", f"{name} {out.splitlines()[0] if code == 0 and out else ''}")
        if name == "node" and code == 0 and out.lstrip("v").split(".")[0].isdigit() and int(out.lstrip("v").split(".")[0]) < 22:
            ok = problem(f"Node.js too old ({out}); install 22 or newer")
    for module in ("numpy", "torch"):
        try:
            __import__(module)
            say("ok", f"Python package {module}")
        except ImportError:
            ok = problem(f"Python package {module} is missing; activate a venv and pip install -r requirements.txt")
    return ok


def upstream() -> bool:
    """webclone/KartSim-src/client at the pinned commit, plus webclone/upstream/*.patch."""
    source = upstream_src.repository(ROOT)
    if source is not None:
        if not upstream_src.present(SRC, source):
            if CHECK:
                return problem("webclone/KartSim-src is stale; rerun this script without --check")
            if CLIENT.is_dir():
                aside = SRC / f"client.old-{os.getpid()}"
                CLIENT.rename(aside)
            try:
                upstream_src.sync(source, SRC)
            except OSError as error:
                return problem(f"could not sync the adjacent KartSim checkout: {error}")
            say("ok", "client sources copied from the adjacent KartSim checkout")
        else:
            say("ok", "client sources are an up-to-date copy of the adjacent KartSim checkout")
    else:
        if not upstream_src.present(SRC):
            if CHECK:
                return problem("webclone/KartSim-src is missing")
            if CLIENT.is_dir():
                aside = SRC / f"client.old-{os.getpid()}"
                CLIENT.rename(aside)
                say("do", f"unknown client copy moved to {aside.name}")
            try:
                upstream_src.fetch(SRC, CACHE, say=lambda text: say("do", text))
            except OSError as error:
                return problem(f"could not download the game client sources: {error}")
        say("ok", f"client sources at pinned commit {upstream_src.COMMIT[:7]}")

    for patch in sorted((WEB / "upstream").glob("*.patch")):
        state = upstream_src.apply_patch(SRC, patch.read_text("utf-8"), check_only=CHECK)
        if state in ("missing", "conflict"):
            return problem(f"patch not applied: {patch.name} ({state})")
        say("ok", f"patch {patch.name}: {state}")
    return True


def npm_packages() -> bool:
    if not CLIENT.is_dir():
        return problem("client sources are missing; fix that step first")
    if (CLIENT / "node_modules" / "esbuild" / "package.json").exists():
        say("ok", "npm packages present")
        return True
    if CHECK:
        return problem("npm packages are missing; rerun without --check")
    npm = shutil.which("npm")
    if not npm:
        return problem("npm not found")
    lock = CLIENT / "package-lock.json"
    command = f'"{npm}" ci' if lock.is_file() else f'"{npm}" install'
    say("do", command)
    if subprocess.run(command, cwd=CLIENT, shell=True).returncode != 0:
        return problem("npm install failed (see the output above)")
    if not (CLIENT / "node_modules" / "esbuild" / "package.json").exists():
        return problem("npm install finished but esbuild is missing")
    say("ok", "npm packages installed")
    return True


def placed() -> bool:
    if not CLIENT.is_dir():
        return problem("client sources are missing; fix that step first")
    missing = [name for name, source in PLACED.items()
               if not (CLIENT / name).is_file() or (CLIENT / name).read_bytes() != source.read_bytes()]
    if not missing:
        say("ok", "bundle inputs are in place")
        return True
    if CHECK:
        return problem(f"missing in webclone/KartSim-src/client: {', '.join(missing)}")
    for name in missing:
        shutil.copyfile(PLACED[name], CLIENT / name)
    say("ok", f"copied {', '.join(missing)} into the client sources")
    return True


def resources() -> bool:
    wanted = json.loads(MANIFEST.read_text("utf-8"))["files"]
    packs = SITE / "p3553"
    missing = [item for item in wanted
               if not (packs / item["name"]).is_file()
               or (packs / item["name"]).stat().st_size != item["size"]]
    if not missing and (SITE / "index.html").is_file() and (SITE / "__p3553" / "resources").is_file():
        say("ok", "resource mirror present")
        return True
    if SKIP_RESOURCES:
        say("skip", "resource mirror is incomplete and --skip-resources was given")
        return True
    if CHECK:
        return problem("resource mirror webclone/site is incomplete; rerun without --check")
    say("do", f"downloading the game resource mirror (~4.5 GB), {len(missing)} pack(s) missing; "
              "interrupting and rerunning resumes")
    for command in ([sys.executable, str(WEB / "mirror.py"), "sync"],
                    [sys.executable, str(WEB / "mirror.py"), "binaries"],
                    [sys.executable, str(WEB / "fetch_packs.py")]):
        if not shown(command, WEB):
            return problem(f"resource download failed: {' '.join(command)}")
    missing = [item for item in wanted
               if not (packs / item["name"]).is_file()
               or (packs / item["name"]).stat().st_size != item["size"]]
    if missing:
        return problem(f"resource mirror is still incomplete ({len(missing)} pack(s)); rerun to resume")
    say("ok", "resource mirror downloaded")
    return True


def build() -> bool:
    if CHECK:
        if (CLIENT / "env-server.mjs").is_file():
            say("ok", "env-server.mjs is built")
            return True
        return problem("env-server.mjs is not built; rerun without --check")
    code, out = quiet([sys.executable, "-c",
                       "import sys; sys.path.insert(0, sys.argv[1]); import train; "
                       "print('TRACK', train.prepare('village_R01')[0])", str(WEB / "rl")])
    if code == 0 and "TRACK village_R01-track.1s" in out:
        say("ok", "training environment built; village_R01 track extracted")
        return True
    return problem("could not build the training environment:\n" + out[-1200:])


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    print(f"project: {ROOT}" + (" (check only)" if CHECK else ""), flush=True)
    # Run every check: the short-circuit of `a and b and c` would hide later problems.
    checks = [tools(), upstream()]
    if CLIENT.is_dir():
        checks += [npm_packages(), placed()]
    ready = all(checks)
    have_resources = resources()
    if ready and have_resources and not CHECK:
        build()
    print()
    if PROBLEMS:
        print(f"{len(PROBLEMS)} item(s) need attention (see [missing] above).")
        return 1
    print("All ready." if CHECK else "All ready. Next: python webclone/rl/train.py --help")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
