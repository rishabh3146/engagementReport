import numpy as np
from collections import deque

class HandActivity:
    def __init__(self):
        self.hist = {}

    def compute(self, tid, kps):
        l_wr, r_wr = kps[9], kps[10]
        if np.any(l_wr == 0) or np.any(r_wr == 0):
            return 0.5

        mid = (l_wr + r_wr) / 2

        if tid not in self.hist:
            self.hist[tid] = deque(maxlen=6)

        h = self.hist[tid]
        h.append(mid)

        if len(h) < 2:
            return 0.5

        motions = [np.linalg.norm(h[i] - h[i-1]) for i in range(1, len(h))]
        m = np.mean(motions)

        if m < 2:
            return 0.45
        elif m < 8:
            return 0.9
        else:
            return 0.2
