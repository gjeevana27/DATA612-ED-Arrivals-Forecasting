"""One-command reproduction of our DATA 612 project.

    python run_pipeline.py                 # full run: every experiment + the test evaluation
    python run_pipeline.py --quick         # smoke test (about 10 minutes on a 2-core CPU), checks that everything runs

What it does:
  1. creates a fresh output folder (it refuses to reuse one, so the test set is only scored once per run)
  2. copies the dataset from data/ (or downloads it if the file is missing)
  3. executes DATA612_ED_Arrivals_Forecasting.ipynb top to bottom with the test evaluation turned on
  4. saves the executed notebook, all result CSVs and all figures in the output folder
  5. runs scripts/noise_floor.py (Poisson noise-floor check) and scripts/check_results.py,
     which compares the results with the numbers in our report
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
NOTEBOOK = os.path.join(HERE, "DATA612_ED_Arrivals_Forecasting.ipynb")
DATA_CSV = os.path.join(HERE, "data", "uihc_ed_arrivals.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: 2 epochs, every 8th training window, 1 config per tuning grid")
    ap.add_argument("--out", default=None,
                    help="output folder (default: outputs/full_run or outputs/quick_run)")
    ap.add_argument("--skip-check", action="store_true", help="do not compare with the report numbers")
    args = ap.parse_args()

    out = os.path.abspath(args.out or os.path.join(HERE, "outputs", "quick_run" if args.quick else "full_run"))
    if os.path.exists(out) and os.listdir(out):
        sys.exit(f"Output folder {out} is not empty. Delete it or pass --out with a new folder.")
    os.makedirs(os.path.join(out, "data"), exist_ok=True)

    if os.path.exists(DATA_CSV):
        shutil.copy(DATA_CSV, os.path.join(out, "data", "uihc_ed_arrivals.csv"))
        print("dataset: copied from data/uihc_ed_arrivals.csv")
    else:
        print("dataset: data/uihc_ed_arrivals.csv not found, the notebook will download it from CRAN's GitHub mirror")

    env = dict(os.environ, ED_OUT_DIR=out, ED_RUN_TEST="1", ED_QUICK="1" if args.quick else "0",
               MPLBACKEND="Agg", TF_CPP_MIN_LOG_LEVEL="2")
    executed = os.path.join(out, "executed_notebook.ipynb")
    cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", NOTEBOOK,
           "--output", executed, "--ExecutePreprocessor.timeout=-1", "--ExecutePreprocessor.kernel_name=python3"]

    print(f"running the notebook ({'quick smoke test' if args.quick else 'full run'}), output in {out}")
    start = time.time()
    subprocess.run(cmd, env=env, check=True)
    print(f"notebook finished in {(time.time() - start) / 60:.1f} minutes")
    print(f"  executed notebook: {executed}")
    print(f"  results:           {os.path.join(out, 'results')}")
    print(f"  figures:           {os.path.join(out, 'figures')}")

    print("\nPoisson noise-floor check (report Section 6.7):")
    subprocess.run([sys.executable, os.path.join(HERE, "scripts", "noise_floor.py"),
                    "--data", os.path.join(out, "data", "uihc_ed_arrivals.csv"),
                    "--out", os.path.join(out, "results", "noise_floor.txt")], check=True)

    if not args.skip_check:
        check = [sys.executable, os.path.join(HERE, "scripts", "check_results.py"), "--out", out]
        if args.quick:
            check.append("--quick")
        sys.exit(subprocess.run(check).returncode)


if __name__ == "__main__":
    main()
