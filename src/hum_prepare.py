"""Build a separate de-hummed Aura feature view on the WHU cluster.

Run in a fresh working directory whose ``cache`` symlink points to the existing raw
sensor-only parquet cache. No model computation is performed on the local machine.
"""

import argparse
from pathlib import Path

import numpy as np
import aura_io
from dehum import dehum
import prepare


def main(data):
    original = aura_io.emg_from_block

    def cleaned(block):
        raw = block[aura_io.EMG].to_numpy(np.float64)
        return aura_io.resample_rows(dehum(raw), 256)

    aura_io.emg_from_block = cleaned
    try:
        prepare.main(data)
    finally:
        aura_io.emg_from_block = original


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    main(parser.parse_args().data)
