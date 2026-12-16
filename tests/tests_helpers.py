"""The language a reply is written in, as the rule in main.py decides it.

Kept on its own so the test reads like the behaviour it is checking:
the rule is the one in `main.on_message`, spelled out, and if that rule
changes the test should fail rather than quietly agreeing with it.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def reply_language(text: str) -> str:
    """What the reply is told to write in, with nothing asked for.

    "" means the model decides on its own, which is what a one-word
    message and an unplaceable line both get.
    """
    from proactive import line_language

    content = (text or "").strip()
    if not content or len(content.split()) <= 1:
        return ""
    return line_language(content)