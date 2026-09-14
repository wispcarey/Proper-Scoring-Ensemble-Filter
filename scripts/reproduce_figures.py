#!/usr/bin/env python
"""Execute the three paper metric notebooks using the current Python interpreter."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from paper_artifacts import MANIFEST, ROOT, selected_files, verify


NOTEBOOKS = {
    "doubling1d": "doubling1d_results.ipynb",
    "lorenz63": "L63_metric_curves.ipynb",
    "lorenz96": "L96_metric_curves.ipynb",
}


def execute_notebook(dataset):
    # Execute the same code cells with IPython, without a separate ZMQ kernel.
    # This also supports offline environments that prohibit local socket binds.
    import nbformat
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    filename = NOTEBOOKS[dataset]
    notebook = nbformat.read(ROOT / "test_notebooks" / filename, as_version=4)
    shell = InteractiveShell.instance()
    os.chdir(ROOT)
    output_dir = ROOT / "save" / "figures" / "executed_notebooks"
    output_dir.mkdir(parents=True, exist_ok=True)
    execution_count = 0
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        execution_count += 1
        with capture_output() as captured:
            result = shell.run_cell(cell.source, store_history=False)
        cell.execution_count = execution_count
        cell.outputs = []
        if captured.stdout:
            cell.outputs.append(nbformat.v4.new_output("stream", name="stdout", text=captured.stdout))
        if captured.stderr:
            cell.outputs.append(nbformat.v4.new_output("stream", name="stderr", text=captured.stderr))
        for output in captured.outputs:
            cell.outputs.append(nbformat.v4.new_output("display_data", data=output.data, metadata=output.metadata))
        if not result.success:
            nbformat.write(notebook, output_dir / filename)
            print(captured.stdout, end="")
            print(captured.stderr, end="", file=sys.stderr)
            result.raise_error()
        print(f"  {filename}: cell {index + 1}/{len(notebook.cells)} completed", flush=True)
    nbformat.write(notebook, output_dir / filename)
    print(f"Completed {filename}; figures are under save/figures/.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", *NOTEBOOKS], default="all")
    parser.add_argument("--timeout", type=int, default=600, help="Maximum seconds per notebook.")
    parser.add_argument("--source", choices=("archive", "local"), default="archive",
                        help="archive verifies downloaded records; local plots records replaced by your reruns.")
    parser.add_argument("--worker", choices=NOTEBOOKS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    if args.worker:
        execute_notebook(args.worker)
        return
    entries = selected_files(json.loads(MANIFEST.read_text()), "results")
    if args.dataset != "all":
        entries = [entry for entry in entries if entry["dataset"] == args.dataset]
    if args.source == "archive":
        errors = verify(ROOT, entries)
        if errors:
            raise SystemExit("\n".join(errors) + "\nDownload/extract the results bundle described in docs/artifacts.md."
                             "\nIf you deliberately replaced records with reruns, use --source local.")
    else:
        print("Plotting local result records; archive checksums are not checked. "
              "Notebook inputs must use the canonical paths and compatible experiment settings.", flush=True)
    for dataset, filename in NOTEBOOKS.items():
        if args.dataset not in {"all", dataset}:
            continue
        print(f"Executing {filename} with {sys.executable}", flush=True)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", dataset],
                       cwd=ROOT, check=True, timeout=args.timeout)


if __name__ == "__main__":
    main()
