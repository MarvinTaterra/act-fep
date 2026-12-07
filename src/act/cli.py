"""Installation and runtime check: package versions, OpenMM platforms and a CUDA context."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import sys


def verify(require_cuda=False, require_ambertools=False):
    import numpy as np
    import openmm as mm
    from openmm import unit

    platforms = [mm.Platform.getPlatform(i).getName()
                 for i in range(mm.Platform.getNumPlatforms())]
    report = {
        "status": "passed", "python": sys.version.split()[0],
        "os": platform.platform(), "openmm": mm.__version__,
        "numpy": np.__version__, "openmm_platforms": platforms,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "packages": {},
        "external_tools": {
            name: shutil.which(name) for name in ("antechamber", "sqm")
        },
    }
    for name in ("act", "pymbar", "openff-toolkit", "openmmforcefields",
                 "pdbfixer", "rdkit"):
        try:
            report["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][name] = None
    if require_cuda or "CUDA" in platforms:
        try:
            system = mm.System(); system.addParticle(1.0)
            integrator = mm.VerletIntegrator(0.001 * unit.picoseconds)
            context = mm.Context(
                system, integrator, mm.Platform.getPlatformByName("CUDA"),
                {"Precision": "mixed", "DeterministicForces": "true"})
            context.setPositions([[0.0, 0.0, 0.0]] * unit.nanometer)
            integrator.step(1)
            report["cuda_context"] = "passed"
            del context, integrator
        except Exception as exc:
            report["cuda_context"] = "failed"
            report["cuda_error"] = str(exc)
            if require_cuda:
                report["status"] = "failed"
    if (require_ambertools
            and not all(report["external_tools"].values())):
        report["status"] = "failed"
        report["ambertools_error"] = (
            "antechamber and sqm must both be available on PATH; activate the "
            "Conda environment before running preparation or tests")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--require-ambertools", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    report = verify(args.require_cuda, args.require_ambertools)
    payload = json.dumps(report, indent=2) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(payload)
    print(payload, end="")
    raise SystemExit(0 if report["status"] == "passed" else 2)


if __name__ == "__main__":
    main()
