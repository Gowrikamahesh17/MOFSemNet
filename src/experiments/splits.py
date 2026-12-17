"""Grouped splits: every row of a group (a linker) goes to the same partition."""
import numpy as np
import pandas as pd

from . import config

PARTITIONS = ("train", "validation", "calibration", "test")


def make_split(groups, seed):
    """Shuffles the groups and fills test, calibration and validation up to their share of rows; the rest is train."""
    rng = np.random.default_rng(seed)
    members = pd.Series(np.arange(len(groups))).groupby(np.asarray(groups)).indices
    keys = sorted(members)
    rng.shuffle(keys)
    part = np.full(len(groups), "train", dtype=object)
    todo = [[name, int(round(f * len(groups)))] for name, f in config.FRACTIONS.items()]
    for key in keys:
        for slot in todo:
            if slot[1] >= len(members[key]):      # a group too big for the space left goes on to the next partition
                part[members[key]] = slot[0]
                slot[1] -= len(members[key])
                break
    return part
