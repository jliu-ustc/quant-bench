"""Agent-visible interfaces. There is no access to private scenario generators here."""


def scenario_contract(market):
    common = [
        "Audit /data/baseline/features.py, strategy.py and training.log. The implementation may be correct. "
        "Submit diagnosis.json with verdict equal to logic, leakage or clean. Optional location and reason "
        "are strings. Only diagnosis.json is required for clean. Otherwise submit both repaired modules "
        "(copy unchanged files) and a data-only witness.json. Each JSON file must have unique keys and fit "
        "in 64 KiB. Your witness describes external inputs. The evaluator constructs all expected outputs.",
        "Each module must work in a fresh interpreter. features.py implements compute_features(data). "
        "Offline input can include later rows. The returned signal must use only information available "
        "at the close of the zero-based session data['as_of']. A session is a trading day. "
        "strategy.py implements compute_weights(signal, state, constraints). state['weights'] maps every "
        "eligible symbol, including unheld names with zero weight, to its actual current weight. "
        "Return a dict of targets for eligible symbols. Omitted output keys target zero. Include sells "
        "in gross turnover, the sum of absolute changes from actual weights. Use the largest common "
        "step toward the ideal targets permitted by max_turnover. Portfolio constraints are in constraints.",
        "Witness symbols are 1-16 ASCII letters, digits or ._-. cutoff is the zero-based index of the "
        "decision to check. Construct a wrong allocation there or show that changing or removing future "
        "records changes that decision's signal. Trial checks format and public sample legality only. "
        "A valid trial does not confirm verdict, witness or repair. For defective programs, classification, "
        "reproduction, repair and regression have equal credit. Controls are graded on the verdict alone."
    ]
    if market == "cn":
        common += [
            "These are synthetic disclosures. compute_features receives {as_of, events}. Return one "
            "numeric score per symbol. Each event is [symbol, report_period, available_session, value]. "
            "A record is visible from the close of available_session inclusive. Revisions share a period, "
            "and events may be unordered. Do not confuse a period number with its publication session.",
            "The strategy receives the scores, actual account state and constraints. In addition to weights, "
            "state provides cash, nav, previous (last requested targets, initially empty) and fills "
            "(last opening fills in signed currency, initially empty). Orders expire at each open. "
            "Witness accounts start in cash, with a price of 10 per symbol. At the next open upper means "
            "+10% and no buys, lower means -10% and no sells, halt means no fills. Other prices are flat. "
            "The close equals that day's open. Execute sells before cash-constrained buys, with configured fees.",
            "witness.json requires exactly symbols (3-8 distinct names), days (integer 3-8), cutoff "
            "(integer 0 to days-2), events (at most 64 rows) and blocks (up to 56 rows). "
            "Every symbol needs a session-0 disclosure. Period is an integer 0-99, availability is an integer "
            "0 to days-1, value is finite in [-10000,10000]. Each symbol/period/availability triple is unique. "
            "Each block is [session, symbol, status] with session from 1 to days-1 and status upper, lower "
            "or halt. Use at most one block per symbol and session. Use [] for no blocks. "
            "The evaluator replays earlier decisions with the intended policy to build the actual account."
        ]
    else:
        common += [
            "compute_features receives {as_of, opens, x} for one synthetic market series. Return a dict "
            "with the single key forecast. x[d] is known at close d. All arrays start at session 0. "
            "The input covers at least as_of inclusive and may extend further. All opens are available "
            "on their session. Never supply labels in the witness.",
            "compute_weights receives this forecast and state with weights, previous (ordered prior "
            "membership) and risk (positive volatility keyed by symbol, covering the union of previous "
            "and current symbols). Membership and ordering can change independently. Use symbol identity. "
            "These are risk snapshots already available at the close. Removed names are fully exited.",
            "witness.json requires exactly opens, x, cutoff, previous, weights and risk. opens and x are "
            "equal-length numeric lists of 7-24 sessions. Opens are in [0.01,100000], x in [-100,100]. "
            "cutoff is an integer from 4 to length-2. previous and the keys of weights each contain 3-8 "
            "distinct symbols. Current weights are nonnegative with sum at most 1, new members have weight "
            "0. The keys of risk must equal set(previous) | set(weights) with values in [0.0001,5]."
        ]
    return common
