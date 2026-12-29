"""Spoken lines. Every number in a line comes from the model's own output."""
NAMES = {"grandpa": "Grandpa", "parent": "Parent", "kid": "Kid"}
ORDINAL = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth"}
ABSENT = {
    "grandpa": "Grandpa is asleep. We go on without him.",
    "parent": "Parent is not answering. We go on without them.",
    "kid": "Kid has headphones on. We go on without them.",
}


def percent(p):
    return "less than 1 percent" if p < 0.01 else f"{p * 100:.0f} percent"


def opening(role, guess):
    p = percent(guess.prob)
    return {
        "kid": f"Easy. {guess.label.capitalize()}. I'm {p} sure.",
        "parent": f"I would say {guess.label}. {p.capitalize()}.",
        "grandpa": f"In my day, that was called {guess.label}. {p.capitalize()}.",
    }[role]


def rebuttal(d):
    who = NAMES.get(d.other)
    if d.action == "agree":
        return f"{who} said {d.label} too. I'm staying."
    if d.action == "concede":
        return (f"Fine, {who}. {d.other_label.capitalize()} was my {ORDINAL[d.other_rank]} answer, "
                f"at {percent(d.other_prob)}. I'll go with {d.label}.")
    if d.other_rank is not None:
        return (f"{d.other_label.capitalize()} was my {ORDINAL[d.other_rank]} answer, {who}, but only "
                f"{percent(d.other_prob)}. I still say {d.label}.")
    if d.other is not None:
        return f"{d.other_label.capitalize()}? That's not even in my top five, {who}. I still say {d.label}."
    return f"I still say {d.label}."


def closing(label):
    return f"The family has decided: {label}." if label else "No verdict. Nobody is changing their mind."
