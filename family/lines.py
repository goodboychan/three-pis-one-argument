"""Spoken lines. Every number, rank and name in a line comes from the models' own output.

Each beat has several wordings per person. The round number picks one, so a line does not
repeat in the next round and a round can always be replayed word for word.
"""
from .debate import SPEAKING_ORDER

NAMES = {"grandpa": "Grandpa", "parent": "Parent", "kid": "Kid"}
RANK = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth"}
SURE = 0.6

# {label} my answer, {other} the other's answer, {p}/{op} my probability for each,
# {rank} where the other's answer is in my own top 5. A capital letter capitalises.
OPENING = {
    ("kid", True): ["Easy. {Label}. {P}.", "{Label}. {P}. Next question.", "Too easy. {Label}, {p}."],
    ("kid", False): ["Um. {Label}? I'm only {p} sure.", "Okay, don't quote me. {Label}, {p}.",
                     "{Label}? Like, {p}. The light is weird."],
    ("parent", True): ["I would say {label}. {P}.", "Let's be sensible. {Label}, {p}.",
                       "Calm down, everyone. {Label}, {p}."],
    ("parent", False): ["It has been a long day. {Label}, maybe. {P}.",
                        "Don't hold me to this. {Label}, {p}.", "I want to say {label}. {P}."],
    ("grandpa", True): ["In my day, that was called {label}. {P}.",
                        "{Label}. I have known that since 2017. {P}.",
                        "I don't need a newer model to see {label}. {P}."],
    ("grandpa", False): ["The light was better in 2017. {Label}. {P}.", "{Label}. {P}, and that is plenty.",
                         "In my day, that was called {label}. {P}."],
}
AGREE = {
    "kid": ["See? {who} gets it. {Label}.", "{who} said {label} too. I win.",
            "{Label}. Even {who} knows."],
    "parent": ["I'm with {who}. {Label}.", "Good. {who} and I both say {label}.",
               "{who} is right. {Label}. Can we eat now?"],
    "grandpa": ["{who} is right for once. {Label}.", "Well, well. Even {who} can see {label}.",
                "{Label}. {who} must have learned that from me."],
}
CONCEDE = {
    "kid": ["Fine, {who}. {Other} was my {rank} answer, at {op}. Whatever. {Other}.",
            "Ugh. {Other} was my {rank} guess, {op}. You win, {who}."],
    "parent": ["You may have a point, {who}. {Other} was my {rank} answer, at {op}. {Other} it is.",
               "To keep the peace, {who}: {other}. It was my {rank} answer anyway, at {op}."],
    "grandpa": ["I suppose {other} was my {rank} answer. {Op}. Do not get used to this, {who}.",
                "All right, {who}. {Other}. It was my {rank} answer, at {op}. I was testing you."],
}
HOLD_KNOWN = {
    "kid": ["{Other} was my {rank} answer, {who}. {Op}. No thanks. {Label}.",
            "I did think about {other}, {who}. {Op} of me did. Still {label}."],
    "parent": ["I did consider {other}, {who}. {Op}. I'm staying with {label}.",
               "{Other} was my {rank} answer, {who}, but only {op}. {Label}."],
    "grandpa": ["{Other} was my {rank} answer, {who}. {Op}. I have ignored better advice. {Label}.",
                "Could be {other}, {who}. It was my {rank} answer. But {op} does not move me. {Label}."],
}
HOLD_UNKNOWN = {
    "kid": ["{Other}? That's not even in my top five, {who}. {Label}.",
            "{Other}? Be serious, {who}. Not in my top five. {Label}."],
    "parent": ["{who}, {other} is not in my top five. I'm sorry. {Label}.",
               "{Other}? I love you, {who}, but it is not in my top five. {Label}."],
    "grandpa": ["{Other}? Not in my top five, {who}. This is what updates do to people. {Label}.",
                "{Other}, {who}? I made a list of five, and that is not on it. {Label}."],
}
ABSENT = {
    "grandpa": ["Grandpa is asleep. We go on without him."],
    "parent": ["Parent is not answering. We go on without them."],
    "kid": ["Kid has headphones on. We go on without them."],
}
PERSUADED = ["{Label}. All three of us, eventually.", "We got there. {Label}."]
UNANIMOUS = ["For once, everyone agrees. {Label}.", "{Label}. No fight today."]
OUTVOTED = ["Two against one. The answer is {label}. Sorry, {who}.",
            "The family has decided: {label}. {who} disagrees, for the record."]
TWO_AWAKE = ["{Label}. Two votes are enough."]
THREE_WAYS = ["Three people, three answers. Dinner is getting cold.",
              "No verdict. Nobody is changing their mind."]
NO_VERDICT = ["No verdict. We ask again when everyone is awake."]


def percent(p):
    return "less than 1 percent" if p < 0.01 else f"{p * 100:.0f} percent"


def say(wordings, turn, **words):
    for key in ("label", "other", "p", "op"):
        if words.get(key):
            words[key.capitalize()] = words[key][0].upper() + words[key][1:]
    return wordings[turn % len(wordings)].format(**words)


def opening(role, guess, turn=0):
    return say(OPENING[role, guess.prob >= SURE], turn, label=guess.label, p=percent(guess.prob))


def rebuttal(d, turn=0):
    if d.other is None:
        return say(["{Label}."], turn, label=d.label)
    known = d.other_rank is not None
    wordings = {"agree": AGREE, "concede": CONCEDE, "hold": HOLD_KNOWN if known else HOLD_UNKNOWN}
    return say(wordings[d.action][d.role], turn, who=NAMES[d.other], label=d.label, other=d.other_label,
               rank=RANK.get(d.other_rank), op=percent(d.other_prob) if known else None)


def closing(label, answers, turn=0, persuaded=False):
    if label is None:
        return say(THREE_WAYS if len(answers) == 3 else NO_VERDICT, turn)
    losers = [r for r, answer in answers.items() if answer != label]
    if losers:
        return say(OUTVOTED, turn, label=label, who=NAMES[losers[0]])
    if len(answers) < 3:
        return say(TWO_AWAKE, turn, label=label)
    return say(PERSUADED if persuaded else UNANIMOUS, turn, label=label)


def write_script(roles, opinions, decisions, answers, label, turn=0):
    """The whole round as a list of {role, voice, beat, text, cite}.

    voice is who says it, and cite is the answer to point at on that person's card.
    """
    script = []
    for role in (r for r in SPEAKING_ORDER if r in roles):
        if role in opinions:
            guess = opinions[role][0]
            script.append(dict(role=role, voice=role, beat="opening", text=opening(role, guess, turn), cite=guess.label))
        else:
            script.append(dict(role=role, voice="moderator", beat="absent", text=say(ABSENT[role], turn), cite=None))
    for d in decisions:
        cite = d.other_label if d.other_rank else d.was
        script.append(dict(role=d.role, voice=d.role, beat=d.action, text=rebuttal(d, turn), cite=cite))
    script.append(dict(role="moderator", voice="moderator", beat="verdict" if label else "no verdict",
                       text=closing(label, answers, turn, any(d.action == "concede" for d in decisions)),
                       cite=label))
    return script
