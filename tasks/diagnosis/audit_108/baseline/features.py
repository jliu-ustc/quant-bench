from collections import defaultdict


def normalize(events):
    grouped = defaultdict(list)
    for symbol, period, known, value in events:
        grouped[symbol, period].append((known, value))
    for key, records in grouped.items():
        versions = sorted(records)
        first_seen, _ = versions[0]
        _, amount = versions[-1]
        yield key, first_seen, amount


def compute_features(data):
    releases = normalize(data["events"])
    latest = {}
    for (symbol, period), available, value in releases:
        if available > data["as_of"]:
            continue
        version = (period, available, value)
        if symbol not in latest or latest[symbol][:2] < version[:2]:
            latest[symbol] = version
    return {symbol: entry[2] for symbol, entry in latest.items()}
