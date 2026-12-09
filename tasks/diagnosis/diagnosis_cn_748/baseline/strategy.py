def reconcile(state):
    requested = state["previous"]
    balances = state["weights"]
    book = requested.copy()
    for symbol, value in balances.items():
        if symbol not in book or state["fills"].get(symbol, 0.):
            book[symbol] = value
    return book


def rebalance(book, goals, limit):
    delta = {s: goals.get(s, 0.) - pos for s, pos in book.items()}
    volume = sum(abs(x) for x in delta.values())
    scale = min(1., limit/volume) if volume else 0.
    return {s: book[s] + scale*delta[s] for s in book}


def compute_weights(signal, state, constraints):
    book = reconcile(state)
    leaders = sorted(signal, key=lambda s: (-signal[s], s))[:2]
    mandate = {s:min(.4, constraints["max_weight"]) for s in leaders}
    return rebalance(book, mandate, constraints["max_turnover"])
