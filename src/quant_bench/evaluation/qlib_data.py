"""Qlib field backed by the current evaluation panel."""
from qlib.data.base import Feature


class PanelField(Feature):
    def load(self, instrument, start_index, end_index, frame):
        # The evaluator supplies exactly one instrument and its stage-bounded calendar.
        return frame[self._name].iloc[start_index:end_index + 1].astype("float32")
