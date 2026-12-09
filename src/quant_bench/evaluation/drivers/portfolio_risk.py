"""Shared by the isolated strategy interpreter and the host. All rates are decimal daily returns."""
import base64
import numpy as np

LOOKBACK = 60
MIN_OBS = 20
SHRINKAGE = 0.5
ANNUAL_SESSIONS = 252


class RiskEstimate:
    def __init__(self, symbols, benchmark, exposure, diagonal, beta, market_variance):
        self.symbols = list(symbols)
        self.benchmark = benchmark
        self.exposure = exposure
        self.diagonal = diagonal
        self.beta = beta
        self.market_variance = market_variance

    def estimate_vector(self, weights):
        gross = weights.sum()
        if gross == 0:
            return None
        active = weights / gross - self.benchmark
        common = self.exposure @ active
        variance = (common @ common + self.market_variance * (self.beta @ active) ** 2
                    + self.diagonal @ (active ** 2))
        return float(100 * np.sqrt(ANNUAL_SESSIONS * max(0., variance)))

    def __call__(self, target_weights):
        if set(target_weights).difference(self.symbols):
            raise ValueError("unknown symbol in risk estimate")
        weights = np.array([target_weights.get(s, 0.) for s in self.symbols], dtype=float)
        if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() > 1.00000001:
            raise ValueError("invalid candidate weights")
        return self.estimate_vector(weights)

    def packet(self):
        data = np.vstack([self.benchmark, self.diagonal, self.beta, self.exposure])
        return [self.symbols, self.market_variance,
                base64.b64encode(data.astype("<f8").tobytes()).decode("ascii")]

    def candidate(self, targets, exits):
        """Reserve the value of blocked exits before estimating the proposed sleeve."""
        if targets.keys() & exits.keys():
            raise ValueError("pending exits cannot be targeted")
        values = np.asarray(list(targets.values()), dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or values.sum() > 1.00000001:
            raise ValueError("invalid candidate weights")
        free = max(0., 1. - sum(exits.values()))
        scale = min(1., free / values.sum()) if values.sum() > 0 else 1.
        return self({**{s: float(v) * scale for s, v in targets.items()}, **exits})

    @classmethod
    def unpack(cls, packet):
        symbols, variance, encoded = packet
        data = np.frombuffer(base64.b64decode(encoded), dtype="<f8").reshape(-1, len(symbols))
        return cls(symbols, data[0], data[3:], data[1], data[2], variance)


def fit_risk(symbols, members, returns, market):
    """Shrink a covariance of completed past returns toward a one-factor market covariance.

    Missing returns are filled with their market component and assigned residual variance.
    The low-rank representation is PSD, including when there are more stocks than dates.
    """
    if not members.any() or len(market) < 2:
        raise ValueError("risk estimation requires index members and two past sessions")
    observed = np.isfinite(returns)
    count = observed.sum(axis=0)
    denominator = np.maximum(count, 1)
    m = np.where(np.isfinite(market), market, 0.)
    x = np.where(observed, returns, 0.)
    xmean = x.sum(axis=0) / denominator
    mmean = (observed.T @ m) / denominator
    x = np.where(observed, x - xmean, 0.)
    mc = np.where(observed, m[:, None] - mmean, 0.)
    mss = (mc * mc).sum(axis=0)
    good = (count >= MIN_OBS) & (mss > 1e-15)
    beta = np.divide((mc*x).sum(axis=0), mss, out=np.ones(len(symbols)), where=good)
    typical = good & members
    beta[~good] = np.median(beta[typical]) if typical.any() else 1.
    residuals = np.where(observed, x - mc * beta, 0.)
    residual_var = (residuals ** 2).sum(axis=0) / np.maximum(count - 1, 1)
    typical_var = residual_var[typical]
    fallback = np.median(typical_var) if len(typical_var) else 0.02 ** 2
    residual_var[~good] = max(1e-10, fallback)
    residuals[:, ~good] = 0.
    completed = (m - m.mean())[:, None] * beta + residuals
    completed -= completed.mean(axis=0)
    missing_share = np.where(good, 1 - count / len(m), 1.)
    diagonal = residual_var * (SHRINKAGE + (1 - SHRINKAGE) * missing_share)
    return RiskEstimate(symbols, members.astype(float) / members.sum(),
                        completed * np.sqrt((1 - SHRINKAGE)/(len(m)-1)), diagonal,
                        beta, float(SHRINKAGE * m.var(ddof=1)))

