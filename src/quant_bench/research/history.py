"""Prepended to the two isolated Python drivers. No project imports in the sandbox."""
import pandas as pd


class MarketHistory:
    """Cache only the rows supplied by the host and hand out disposable snapshots."""

    def __init__(self):
        self._frame = pd.DataFrame()

    def window(self, delta, since):
        prior = self._frame
        if len(prior):
            prior = prior.loc[prior.date >= since]
        self._frame = pd.concat([prior, delta], ignore_index=True) if len(prior) else delta
        snapshot = self._frame.copy(deep=True)
        snapshot.columns = self._frame.columns.copy(deep=True)
        return snapshot

    def advance(self, delta):
        if delta:
            block = pd.DataFrame.from_records(delta)
            if self._frame.empty:
                self._frame = block
            else:
                # A whole day of missing numeric values is inferred as object.
                # Match from_records on the combined rows without reparsing old records.
                previous = self._frame
                for k in block.columns[block.dtypes.ne(previous.dtypes)]:
                    if block[k].dtype == object and block[k].isna().all():
                        block[k] = block[k].astype(float)
                    elif previous[k].dtype == object and previous[k].isna().all():
                        previous[k] = previous[k].astype(float)
                self._frame = pd.concat([previous, block], ignore_index=True)
        # Inputs contain only JSON scalars. Pandas deep copies still share the
        # underlying column labels, so detach those as well.
        snapshot = self._frame.copy(deep=True)
        snapshot.columns = self._frame.columns.copy(deep=True)
        return snapshot
