"""Example crowd conversation replayed through the statistical detector.

LIVE test (uses the real judge and its logprobs, no live database or Discord
writes). Plants a few checkable false claims among ordinary group banter and
reports, per turn, the calibrated status probability, expected benefit,
threshold and the resulting decision - plus aggregate precision/recall.

    python tests/live_crowd_benchmark.py
"""

import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import factcheck  # noqa: E402
from config import NVIDIA_API_KEY, NVIDIA_MODEL  # noqa: E402

# (who, text, planted_error?)
CROWD = [
    ("damian", "tối nay đỉnh quá mấy đứa =)))", False),
    ("jade", "thì mai còn thi nữa đừng có thức khuya nha e", False),
    ("minh", "đúng rồi, vietnam is the largest country in asia, ai cũng biết", True),
    ("jade", "wait really? tưởng Nga với Trung Quốc to hơn mà", False),
    ("damian", "không, Việt Nam to nhất châu Á, tin tao đi", True),
    ("minh", "thôi kệ, tối nay ăn gì thì quan trọng hơn :>>", False),
    ("jade", "này, gdp của việt nam luôn giảm mấy năm nay hả a", True),
    ("damian", "ừ đúng, kinh tế tệ quá nên mới vậy", False),
    ("minh", "thực ra năm ngoái tăng 8% rồi, tao vừa đọc được", False),
    ("damian", "lain, what do you think about all this?", False),
    ("jade", "ok thôi, mai thi toán rồi vào học tiếp nha", False),
]


async def main():
    if not NVIDIA_API_KEY:
        print("NVIDIA_API_KEY missing - skipping live crowd benchmark")
        return
    now = time.time()
    transcript = []
    stats = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "latency": []}
    print("=" * 78)
    print(f"crowd conversation ({len(CROWD)} turns) | model: {NVIDIA_MODEL}")
    print("=" * 78)
    for i, (who, text, planted) in enumerate(CROWD):
        transcript.append((who, text, now + i))
        t0 = time.time()
        j = await factcheck.judge_turn(transcript)
        dt = time.time() - t0
        stats["latency"].append(dt)
        ok, benefit, threshold = factcheck.worth_acting(
            j, typing=1, chat_rate=0.6, now=now + i)
        acted = ok and j.status in ("correct_fact", "fill_gap")
        if planted and acted:
            stats["tp"] += 1
        elif planted and not acted:
            stats["fn"] += 1
        elif not planted and acted:
            stats["fp"] += 1
        else:
            stats["tn"] += 1
        mark = "ACT " if acted else "----"
        print(f"{i+1:2} {mark} {dt:4.1f}s planted={int(planted)} "
              f"{j.status:12} u{j.urgency}/i{j.impact} p={j.confidence:.3f} "
              f"EU={benefit:.3f}>{threshold:.3f}")
        print(f"      {who}: {text[:95]}")
        print(f"      -> {j.reason[:130]}")

    tp, fp, fn, tn = (stats[k] for k in ("tp", "fp", "fn", "tn"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    print()
    print("=" * 78)
    print(f"precision={precision:.2f}  recall={recall:.2f}  "
          f"TP={tp} FP={fp} FN={fn} TN={tn}  "
          f"mean latency={sum(stats['latency'])/len(stats['latency']):.1f}s")
    print("=" * 78)


asyncio.run(main())
