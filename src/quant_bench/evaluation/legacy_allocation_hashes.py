"""Verified source transitions whose new branches are disabled on archived v1 contracts."""

SOURCE_TRANSITIONS = {
    "evaluation/portfolio.py": (
        "fb769a69bd815b79ef14107cb85349e07e01febbb406357bceef8826a15f8fb2",
        "bab6697a72dd311301ffe88462416fbf664665b4e69afca97d92d5e7491dd6d4",
    ),
    "evaluation/allocation.py": (
        "4700167b8e95ade2dcadeea0472c65a5ad0656234e42d250b5c44e950330443f",
        "42c61690d8102ae0acacf83d51cb53f27a899acb9efe7a8cbd808ef16b138548",
    ),
}


def v1_source(path, digest):
    transition = SOURCE_TRANSITIONS.get(path)
    return transition[1] if transition and digest == transition[0] else digest
