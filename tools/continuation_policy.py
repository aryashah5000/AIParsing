"""Validation-only plateau detection; training loss remains diagnostic."""
import math


class PlateauPolicy:
    def __init__(self, score, common_floor, min_delta=.001, patience=3):
        if not all(math.isfinite(x) for x in (score, common_floor, min_delta)) or min_delta < 0 or patience < 1:
            raise ValueError('Invalid plateau policy')
        self.best = score
        self.anchor = score
        self.common_floor = common_floor
        self.min_delta = min_delta
        self.patience = patience
        self.stale = 0

    def observe(self, score, common):
        if not all(math.isfinite(x) for x in (score, common)):
            raise ValueError('Validation scores must be finite')
        feasible = common >= self.common_floor
        best = feasible and score > self.best
        if best:
            self.best = score
        meaningful = feasible and score > self.anchor + self.min_delta
        if meaningful:
            self.anchor, self.stale = score, 0
        else:
            self.stale += 1
        return dict(feasible=feasible, new_best=best, meaningful=meaningful,
                    stale=self.stale, stop=self.stale >= self.patience)

    def state_dict(self):
        return dict(self.__dict__)

    @classmethod
    def from_state(cls, state):
        policy = cls(state['best'], state['common_floor'], state['min_delta'], state['patience'])
        policy.__dict__.update(state)
        return policy
