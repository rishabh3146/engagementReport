from collections import deque

class EngagementTracker:
    def __init__(self, window=30):
        self.hist = {}
        self.window = window

    def compute_E(self, h, b, a):
        return 0.4*h + 0.25*b + 0.2*a

    def update(self, tid, E):
        if tid not in self.hist:
            self.hist[tid] = deque(maxlen=self.window)
        self.hist[tid].append(E)

    def smooth(self, tid):
        if tid not in self.hist or len(self.hist[tid]) == 0:
            return 0.0
        return sum(self.hist[tid]) / len(self.hist[tid])
