"""Runs the whole pipeline in order.   python run_all.py   (add --fast for a quick test run)"""
import subprocess
import sys

fast = ["--fast"] if "--fast" in sys.argv else []
steps = [["src/prepare_data.py"], ["src/train_models.py", *fast], ["src/susceptibility_map.py"],
         ["src/make_report.py"]]
for step in steps:
    print(f"\n{'=' * 70}\n>>> python {' '.join(step)}\n{'=' * 70}")
    if subprocess.run([sys.executable, *step]).returncode != 0:
        sys.exit(f"Stopped: {step[0]} failed.")
print("\nAll steps finished. Start the web app with:  python webapp/app.py")
