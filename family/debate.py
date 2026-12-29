"""The rules of one round. Pure functions: no models, no network, no clock."""
from collections import Counter
from dataclasses import asdict, dataclass

SPEAKING_ORDER = ("kid", "parent", "grandpa")
DEFAULT_YIELD = {"kid": 0.35, "parent": 0.20, "grandpa": 0.05}


@dataclass(frozen=True)
class Guess:
    label: str
    prob: float


@dataclass(frozen=True)
class Decision:
    """What one device does on its turn, with the numbers its line is built from."""

    role: str
    action: str  # "agree", "concede" or "hold"
    label: str  # answer after this turn
    was: str  # answer before this turn
    was_prob: float
    other: str | None = None  # who it agrees with, concedes to or argues against
    other_label: str | None = None
    other_rank: int | None = None  # 1-based rank in my own top 5; None if absent
    other_prob: float | None = None  # my own probability for the other's answer

    def to_dict(self):
        return asdict(self)


def decide(role, ranked, others, yield_width):
    """Decide whether `role` keeps or changes its answer.

    ranked: this device's own top 5 Guess list, best first.
    others: {role: current answer} for the other devices that are awake.
    """
    mine = ranked[0]
    speakers = [r for r in SPEAKING_ORDER if r in others and r != role]
    base = dict(role=role, was=mine.label, was_prob=mine.prob)

    # An answer somebody already shares is never given up: that would break a majority.
    for other in speakers:
        if others[other] == mine.label:
            return Decision(action="agree", label=mine.label, other=other,
                            other_label=mine.label, other_rank=1, other_prob=mine.prob, **base)

    ranks = {g.label: (i, g.prob) for i, g in enumerate(ranked, 1)}
    known = [(o, *ranks[others[o]]) for o in speakers if others[o] in ranks]
    # Highest own probability first; max() keeps the earlier speaker on a tie.
    best = max(known, key=lambda k: k[2], default=None)
    if best is None:
        other = speakers[0] if speakers else None
        return Decision(action="hold", label=mine.label, other=other,
                        other_label=others.get(other), **base)

    other, rank, prob = best
    action = "concede" if mine.prob - prob < yield_width else "hold"
    label = others[other] if action == "concede" else mine.label
    return Decision(action=action, label=label, other=other, other_label=others[other],
                    other_rank=rank, other_prob=prob, **base)


def verdict(answers):
    """The answer at least two devices share, or None. One device, one vote."""
    if not answers:
        return None
    label, votes = Counter(answers.values()).most_common(1)[0]
    return label if votes >= 2 else None


def run_round(opinions, ask):
    """Play the rebuttals in order.

    opinions: {role: ranked Guess list} for the devices that answered.
    ask(role, ranked, others) -> Decision, or None if the device stopped responding.
    Returns (final answers, decisions, verdict).
    """
    answers = {r: opinions[r][0].label for r in SPEAKING_ORDER if r in opinions}
    decisions = []
    if len(answers) > 1:
        for role in list(answers):
            others = {r: a for r, a in answers.items() if r != role}
            decision = ask(role, opinions[role], others)
            if decision is not None:
                answers[role] = decision.label
                decisions.append(decision)
    return answers, decisions, verdict(answers)
