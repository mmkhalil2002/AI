from dataclasses import dataclass


@dataclass(frozen=True)
class Readiness:
    mode: str
    synchronized: bool
    digest: str


@dataclass(frozen=True)
class CommandResult:
    command_id: int
    requested_targets: dict[str, float]
    accepted_targets: dict[str, float]
    status: str = "accepted"
