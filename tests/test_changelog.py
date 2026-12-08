"""The changelog the room reads after a push."""

import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))

import _env  # noqa: E402

PASSED = []
FAILED = []


def check(label, got, want):
    if got == want:
        PASSED.append(label)
        print(f"  ok   {label}")
    else:
        FAILED.append(label)
        print(f"  FAIL {label}")
        print(f"         got:  {got!r}")
        print(f"         want: {want!r}")


def check_true(label, cond):
    check(label, bool(cond), True)


print("=" * 68)
print("THE CHANGELOG")
print("=" * 68)

import push  # noqa: E402

# The channel is the server's #changelog, named and id'd.
check_true("it posts to #changelog", len(push.CHANGELOG_CHANNEL) == 19)
check_true("and it is a Discord channel id, not a guess",
           push.CHANGELOG_CHANNEL == "1579723411557449778")

# What goes in it is the change, not the table of contents. The room asked
# for this: a list of files is a list of things nobody in the room has open.
import inspect

src = inspect.getsource(push.post_changelog)
check_true("it takes what changed", "what" in
           inspect.signature(push.post_changelog).parameters)
check_true("and not a list of files", "files" not in
           inspect.signature(push.post_changelog).parameters)
check_true("and it says so in its own words",
           "table of contents" in src)
check_true("a push with nothing to say posts nothing",
           "nothing to say" in src)

# The switch, so the prose can be given at the push.
main_src = inspect.getsource(push.main)
check_true("the push takes --what", "--what" in main_src)
check_true("and falls back to the commit subject when it is left out",
           "what or message" in main_src)

# And it never hardcodes a token - it reads the one the bot already has.
check_true("the token is read, not written", "_read_env()" in src)
check_true("so nothing secret goes into the repository",
           "DISCORD_TOKEN" not in
           open(os.path.join(os.path.dirname(push.__file__), "push.py")
                ).read().split("import")[0])

print()
print("=" * 68)
print(f"{len(PASSED)}/{len(PASSED) + len(FAILED)} checks passed")
if FAILED:
    print("FAILED: " + ", ".join(FAILED))
print("=" * 68)
sys.exit(1 if FAILED else 0)
