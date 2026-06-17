import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_MARKER = os.path.join(ROOT, "data", "BRCA", "labels_tr.csv")


def main():
    if not os.path.exists(DATA_MARKER):
        subprocess.run(["bash", os.path.join(ROOT, "download_data.sh")], check=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "train.py")], check=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "evaluate.py")], check=True)


if __name__ == "__main__":
    main()
