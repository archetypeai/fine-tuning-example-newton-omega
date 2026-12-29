#!/usr/bin/env python3
"""
Upload the SWaT subset CSVs to the Archetype AI platform.

Usage:
    python 2_upload/upload_files.py                 # uploads all of data/subset/*.csv
    python 2_upload/upload_files.py path/to/a.csv   # uploads specific files

The uploaded filename becomes the file_id referenced by the job scripts. A name that is
already there is skipped: sending it again would replace the stored copy, and a job still in the
queue would fail to read it. To upload changed data, set FILE_SUFFIX.
"""

import glob
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atai  # noqa: E402  (shared client, base URL, pagination)
DATA_DIR = str(atai.SUBSET_DIR)

# Optional suffix appended to each file_id (before .csv): uploads changed data under new
# ids.
FILE_SUFFIX = atai.env("FILE_SUFFIX", "")


def to_file_id(filename: str) -> str:
    if FILE_SUFFIX and filename.endswith(".csv"):
        return f"{filename[:-4]}{FILE_SUFFIX}.csv"
    return filename


def upload_file(file_path: str) -> str:
    name = to_file_id(os.path.basename(file_path))
    if atai.uploaded(name):
        print(f"  {name} ... already uploaded, skipped")
        return name
    print(f"  {name} ({os.path.getsize(file_path) / 1024:.0f} KB) ... ", end="", flush=True)
    with tempfile.TemporaryDirectory() as d:  # the client names the file after its path
        file_id = atai.client().files.local.upload(shutil.copyfile(file_path, os.path.join(d, name)))["file_id"]
    print(f"done (file_id={file_id})")
    return file_id


def main() -> None:
    paths = sys.argv[1:] or sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
    if not paths:
        print("No files found. Run 1_prepare_data/make_subset.py first.")
        sys.exit(1)

    print(f"Uploading {len(paths)} files to {atai.BASE} ...")
    for path in paths:
        upload_file(path)
    print("All uploads complete.")


if __name__ == "__main__":
    main()
