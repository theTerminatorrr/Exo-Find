"""How well does 'raw median is not zero' separate the labels? Uses no astronomy.

Run: python -m src.artifact_check            (training file)
"""
import numpy as np

from src.data_loader import load_data


def median_rule(X, y):
    flag = np.median(X, axis=1) != 0
    return {"planets_flagged": int((flag & (y == 1)).sum()), "planets": int((y == 1).sum()),
            "others_flagged": int((flag & (y == 0)).sum()), "others": int((y == 0).sum())}


if __name__ == "__main__":
    print(median_rule(*load_data("train")))
