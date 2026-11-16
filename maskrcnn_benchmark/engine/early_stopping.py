"""Validation-based stopping state, stored alongside optimizer checkpoints."""

import math


class EarlyStopping(object):
    def __init__(self, patience, min_delta=0.0, min_iterations=0, state=None):
        if patience < 1 or min_delta < 0 or not math.isfinite(min_delta) or min_iterations < 0:
            raise ValueError('Invalid early stopping patience, min_delta or min_iterations')
        self.patience = patience
        self.min_delta = min_delta
        self.min_iterations = min_iterations
        self.state = dict(state or {})
        self.state.setdefault('best_score', None)
        self.state.setdefault('reference_score', None)
        self.state.setdefault('bad_evaluations', 0)
        self.state.setdefault('learning_rates', None)

    def update(self, score, iteration, learning_rates):
        """Return (new best checkpoint, stop), using mIoU on a 0–1 scale."""
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Validation mIoU must be finite and between 0 and 1')
        state = self.state
        improved = state['best_score'] is None or score > state['best_score']
        if improved:
            state['best_score'] = score
            state['best_iteration'] = iteration
        previous_rates = state['learning_rates']
        reduced = previous_rates is not None and any(
            current < previous for current, previous in zip(learning_rates, previous_rates)
        )
        state['learning_rates'] = tuple(learning_rates)
        if (state['reference_score'] is None or reduced or
                score > state['reference_score'] + self.min_delta or
                iteration < self.min_iterations):
            state['reference_score'] = score
            state['bad_evaluations'] = 0
        else:
            state['bad_evaluations'] += 1
        stop = iteration >= self.min_iterations and state['bad_evaluations'] >= self.patience
        state['stopped'] = stop
        return improved, stop

    def state_dict(self):
        return dict(self.state)
