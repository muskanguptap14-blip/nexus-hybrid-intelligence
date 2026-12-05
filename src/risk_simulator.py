"""Probabilistic risk propagation for NEXUS.

Simulates how the risk of one message can influence messages that share an
entity (domain, phone number, ...) with it.

This is a mathematical simulation on hypothetical scores, not a calibrated
probability model and not proof of a real-world scam.
"""

from __future__ import annotations

from collections import defaultdict

Graph = dict[str, list[str]]  # message id -> entity ids
Scores = dict[str, float]  # message id -> risk in [0, 1]

DEFAULT_WEIGHT = 0.30
DEFAULT_ITERATIONS = 3


def combine(*probabilities: float) -> float:
    """Combine independent probabilities: 1 - (1-p1)(1-p2)...  Stays in [0, 1]."""
    remaining = 1.0
    for p in probabilities:
        remaining *= 1.0 - p
    return 1.0 - remaining


def build_entity_index(graph: Graph) -> dict[str, list[str]]:
    """Invert message -> entities into entity -> messages."""
    entity_index: defaultdict[str, list[str]] = defaultdict(list)
    for message_id, entity_ids in graph.items():
        for entity_id in entity_ids:
            entity_index[entity_id].append(message_id)
    return dict(entity_index)


def calculate_entity_risk(
    entity_index: dict[str, list[str]], risk_scores: Scores
) -> Scores:
    """Entity risk = highest risk among its messages (conservative)."""
    return {
        entity_id: max(risk_scores[m] for m in message_ids)
        for entity_id, message_ids in entity_index.items()
    }


def calculate_influence(
    message_id: str,
    graph: Graph,
    entity_risks: Scores,
    weight: float = DEFAULT_WEIGHT,
) -> float:
    """Combined influence on a message from the entities it contains."""
    influences = [weight * entity_risks[e] for e in graph.get(message_id, [])]
    return combine(*influences)


def propagate_risk(
    graph: Graph,
    risk_scores: Scores,
    iterations: int = DEFAULT_ITERATIONS,
    weight: float = DEFAULT_WEIGHT,
) -> Scores:
    """Run synchronous propagation and return new scores (input is untouched)."""
    entity_index = build_entity_index(graph)
    current = dict(risk_scores)  # copy: the original scores stay preserved

    for _ in range(iterations):
        entity_risks = calculate_entity_risk(entity_index, current)
        # Every new score is computed from `current`, then all are swapped in
        # together, so dictionary order cannot change the result.
        current = {
            message_id: combine(
                risk, calculate_influence(message_id, graph, entity_risks, weight)
            )
            for message_id, risk in current.items()
        }

    return current


def remove_entity(graph: Graph, entity_id: str) -> Graph:
    """Return a copy of ``graph`` without ``entity_id`` (hypothetical action)."""
    return {
        message_id: [e for e in entity_ids if e != entity_id]
        for message_id, entity_ids in graph.items()
    }


def print_scores(title: str, scores: Scores) -> None:
    print(f"\n{title}")
    for message_id, risk in scores.items():
        print(f"{message_id}: {risk:.2f}")


def main() -> None:
    graph: Graph = {
        "msg_1": ["domain_A"],
        "msg_2": ["domain_A"],
        "msg_3": ["domain_A", "phone_B"],
        "msg_4": ["phone_B"],
    }
    risk_scores: Scores = {"msg_1": 0.80, "msg_2": 0.10, "msg_3": 0.15, "msg_4": 0.05}

    print_scores("A. INITIAL RISK SCORES", risk_scores)

    propagated = propagate_risk(graph, risk_scores)
    print_scores("B. AFTER PROPAGATION", propagated)

    intervened = propagate_risk(remove_entity(graph, "domain_A"), risk_scores)
    print_scores("C. AFTER REMOVING domain_A (rerun from original scores)", intervened)

    print("\nCHANGE CAUSED BY THE INTERVENTION")
    for message_id in risk_scores:
        print(f"{message_id}: {propagated[message_id]:.2f} -> {intervened[message_id]:.2f}")

    assert all(0.0 <= r <= 1.0 for r in [*propagated.values(), *intervened.values()])


if __name__ == "__main__":
    main()