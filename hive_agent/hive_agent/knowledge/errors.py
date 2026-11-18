"""Errors of the knowledge pipeline."""


class KnowledgeError(Exception):
    """A request the knowledge layer must refuse: a missing, malformed or stale index, a cache that is not at the
    fleet pin, an unknown robot, a fleet file it cannot read, an unresolvable profile."""


class ExtractError(Exception):
    """A file an extractor cannot parse; extract_repo turns it into a gap line, never into a guessed fact."""
