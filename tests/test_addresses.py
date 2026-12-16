"""Does the new name-addressing test get the real cases right?

These are the messages from the log that contain the bot's name, and what
each of them actually is.

The check the bot really makes excludes the names that belong to somebody
else in the room - "lain" is the bot's short name and also Damian's name
- so that is modelled here too.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _env import ROOT, need  # noqa: E402

sys.path.insert(0, ROOT)

from people import (addresses_bot, name_collisions, names_in,  # noqa: E402
                    says_bot_name)

NAMES = ("lain2", "lain", "lainy")
ROSTER = [
    {"id": "1", "name": "Lain", "plain": "Lain"},
    {"id": "2", "name": "𝐣𝐚𝐝𝐞_𝐦𝟖", "plain": "jade_m8"},
]

COLLISIONS = name_collisions(NAMES, ROSTER)
STRICT = tuple(n for n in NAMES if n not in COLLISIONS)

CASES = [
    # (message, is it addressed to the bot?)
    ("Sup lain", True),
    ("Yo lain she went to sleep", True),
    ("U hear me, lain?", False),   # not in the first two words
    ("Lain", False),                # Damian telling Jade his name
    ("E yeu lain2 hon ca toi", False),
    ("E có yêu lain2 hơn cả tỏi đâu", False),
    ("Th e thich lain nay duoc chx", False),
    ("Mốt chắc lain2 cướp luôn e từ lain", False),
    ("Mà thấy sao nó ko dc tự nhiên cho lắm", False),
    ("=))) ulatr tổng tài qus", False),
    ("Lainy lainy odyssey, whos the wisest of all prey", True),
    ("ULATR LAIN ĐÂU R", True),
    # A shout draws the name out. "LAINNNNNNNNNN" is Lain with the last
    # letter held down, and the word boundary used to refuse it - so a
    # message shouting the bot's name read as not naming it, and the
    # gate behind this check dropped it. The labelled set caught it: one
    # of the three errors that appeared in every arm.
    #
    # And a shout is an address even on its own, which a plain name is
    # not: nobody introduces themselves by holding a letter down. The
    # log has Jade writing the bare shout and the bot answering it.
    ("LAINNNNNNNNNN", True),
    ("LaiNNNN", True),
    ("LAINNNN help", True),
    # A plain bare name still belongs to the model: that is Damian giving
    # his name, and the bot answering it would answer its own name every
    # time somebody introduced themselves.
    ("LAIN", False),
    ("Lain", False),
    # And a name that merely starts the same way is still not an address.
    ("lainfield", False),
    ("lainy", True),
]

passed = 0
for text, want in CASES:
    got = addresses_bot(text, NAMES, exclude=COLLISIONS)
    ok = got == want
    passed += ok
    print(f"  {'ok  ' if ok else 'FAIL'} addressed={got!s:5s} want={want!s:5s} "
          f"mentions_name={says_bot_name(text, NAMES)!s:5s} {text!r}")

print(f"collisions: {COLLISIONS}")
print(f"strict names: {STRICT}")

# The collision has to be found, and only for the names that really clash.
assert COLLISIONS == {"lain": "Lain"}, COLLISIONS
assert STRICT == ("lain2", "lainy"), STRICT

# The names that are used, not just whether one of them is used.
assert names_in("Lainy lainy odyssey", NAMES) == ("lainy",)
assert names_in("nothing here", NAMES) == ()

print(f"{passed}/{len(CASES)} passed")
sys.exit(0 if passed == len(CASES) else 1)


# A shout can hold any letter down, not only the last one. The room's
# own log has "laiinn" and "laiiiin" - the vowel drawn out - and both
# were read as not naming the bot at all, so a message calling it by
# name got no answer. Jade's complaint was that she had to call
# "lainnnn" to be answered; these are her calling it.
assert addresses_bot("laiinn", NAMES), "a drawn-out vowel is an address"
assert addresses_bot("laiiiin", NAMES), "and a longer one"
assert addresses_bot("lainnn", NAMES)
assert addresses_bot("LAINNNNNNNNNN", NAMES)
assert names_in("laiinn", NAMES) == ("lain",), "and the name matcher agrees"
assert names_in("laid out", NAMES) == ()
assert not addresses_bot("lainfield", NAMES), "a name that merely starts the same way is not one"
assert addresses_bot("lainnn im bored too", NAMES), "a shout with words after it"
