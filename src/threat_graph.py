"""Threat graph for NEXUS.

Extracts entities (domains, email domains, phone numbers, brands) from
messages and links messages that share an entity.

A shared indicator suggests a relationship, not proof of a coordinated scam.
Raw phone numbers and raw message text are never written to the exported graph.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "sms_spam.csv"
GRAPH_PATH = PROJECT_ROOT / "data" / "processed" / "threat_graph.json"

URL_PATTERN = re.compile(r"(?:https?://|www\.)[^\s<>'\"]+", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[A-Z0-9._%+-]+@([A-Z0-9.-]+\.[A-Z]{2,})\b", re.IGNORECASE)
PHONE_PATTERN = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")

MIN_PHONE_DIGITS = 10
MAX_PHONE_DIGITS = 15
TRAILING_PUNCTUATION = ".,;:!?)]}'\""

BRANDS = {
    "paypal": re.compile(r"\bpay\s?pal\b", re.IGNORECASE),
    "amazon": re.compile(r"\bamazon\b", re.IGNORECASE),
    "google": re.compile(r"\bgoogle\b", re.IGNORECASE),
    "apple": re.compile(r"\bapple\b", re.IGNORECASE),
    "microsoft": re.compile(r"\bmicrosoft\b", re.IGNORECASE),
    "netflix": re.compile(r"\bnetflix\b", re.IGNORECASE),
}


def _entity(entity_type: str, key: str, label: str) -> dict:
    """Build an entity node. The id is '<type>:<key>', so equal keys merge."""
    return {"id": f"{entity_type}:{key}", "type": entity_type, "label": label}


def _normalise_domain(host: str) -> str:
    host = host.lower().rstrip(".")
    return host[4:] if host.startswith("www.") else host


def _domain_from_url(raw_url: str) -> str | None:
    url = raw_url.rstrip(TRAILING_PUNCTUATION)
    if not url.lower().startswith(("http://", "https://")):
        url = "http://" + url  # urlparse needs a scheme to find the host
    try:
        host = urlparse(url).hostname
    except ValueError:
        return None
    return _normalise_domain(host) if host else None


def extract_entities(message: str) -> list[dict]:
    """Return unique entity nodes found in ``message``."""
    if not isinstance(message, str):
        raise TypeError("Message must be a string")

    entities: dict[str, dict] = {}

    # A. URL domains
    for match in URL_PATTERN.finditer(message):
        domain = _domain_from_url(match.group())
        if domain:
            entity = _entity("domain", domain, domain)
            entities[entity["id"]] = entity

    # B. Email domains (same id as a URL domain, so they merge)
    for match in EMAIL_PATTERN.finditer(message):
        domain = _normalise_domain(match.group(1))
        entity = _entity("domain", domain, domain)
        entities[entity["id"]] = entity

    # C. Phone numbers: hashed id, masked label
    for match in PHONE_PATTERN.finditer(message):
        digits = re.sub(r"\D", "", match.group())
        if not MIN_PHONE_DIGITS <= len(digits) <= MAX_PHONE_DIGITS:
            continue
        digest = hashlib.sha256(digits.encode()).hexdigest()[:12]
        entity = _entity("phone", digest, f"***{digits[-4:]}")
        entities[entity["id"]] = entity

    # D. Brand mentions (a mention is not proof of impersonation)
    for brand, pattern in BRANDS.items():
        if pattern.search(message):
            entity = _entity("brand", brand, brand)
            entities[entity["id"]] = entity

    return list(entities.values())


def build_graph(records: list[dict]) -> dict:
    """Build message and entity nodes, 'contains' edges, and an entity index."""
    nodes: dict[str, dict] = {}
    edges: list[dict] = []
    entity_index: defaultdict[str, list[str]] = defaultdict(list)

    for position, record in enumerate(records, start=1):
        message_id = record.get("id") or f"msg_{position:05d}"
        nodes[message_id] = {
            "id": message_id,
            "type": "message",
            "label": record.get("label"),
        }

        for entity in extract_entities(record["message"]):
            nodes.setdefault(entity["id"], entity)
            edges.append(
                {"source": message_id, "target": entity["id"], "relation": "contains"}
            )
            entity_index[entity["id"]].append(message_id)

    return {
        "nodes": list(nodes.values()),
        "edges": edges,
        "entity_index": dict(entity_index),
    }


def find_related_messages(graph: dict, message_id: str) -> list[str]:
    """Return other messages that share at least one entity with ``message_id``."""
    entity_ids = {
        edge["target"] for edge in graph["edges"] if edge["source"] == message_id
    }

    related: set[str] = set()
    for entity_id in entity_ids:
        related.update(graph["entity_index"].get(entity_id, []))

    related.discard(message_id)
    return sorted(related)


def load_records(path: Path = DATA_PATH) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    return [
        {"id": f"msg_{i:05d}", "message": str(row.message), "label": int(row.label)}
        for i, row in enumerate(df.itertuples(index=False), start=1)
    ]


def save_graph(graph: dict, path: Path = GRAPH_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(graph, file, indent=2)


def main() -> None:
    graph = build_graph(load_records())
    save_graph(graph)

    node_types = Counter(node["type"] for node in graph["nodes"])
    entity_total = sum(count for kind, count in node_types.items() if kind != "message")

    print("NEXUS THREAT GRAPH")
    print(f"Total message nodes: {node_types['message']}")
    print(f"Total entity nodes:  {entity_total}")
    print(f"Total edges:         {len(graph['edges'])}")

    shared = {k: v for k, v in graph["entity_index"].items() if len(v) > 1}
    print("\nMost connected entities:")
    for entity_id, message_ids in sorted(
        shared.items(), key=lambda item: len(item[1]), reverse=True
    )[:5]:
        print(f"  {entity_id}: {len(message_ids)} messages")

    if shared:
        sample_id = next(iter(shared.values()))[0]
        print(f"\nMessages related to {sample_id}:")
        print(" ", find_related_messages(graph, sample_id))
    else:
        print("\nNo shared entities found in this dataset.")

    print(f"\nSaved: {GRAPH_PATH}")


if __name__ == "__main__":
    main()