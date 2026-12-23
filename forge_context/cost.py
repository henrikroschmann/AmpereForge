"""Compaction break-even estimates from caller-supplied measured workload costs."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Turn:
    uncached_input_tokens: int
    output_tokens: int
    prefill_tokens_per_s: float
    decode_tokens_per_s: float
    other_s: float = 0.0

    def seconds(self):
        for value in (self.uncached_input_tokens, self.output_tokens):
            if type(value) is not int or value < 0:
                raise ValueError("invalid token count")
        for value in (self.prefill_tokens_per_s, self.decode_tokens_per_s):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("positive measured rate required")
        if type(self.other_s) not in (int, float) or not math.isfinite(self.other_s) or self.other_s < 0:
            raise ValueError("invalid other cost")
        return self.uncached_input_tokens/self.prefill_tokens_per_s + self.output_tokens/self.decode_tokens_per_s + self.other_s


def compare(unchanged, compacted, *, compaction_s, minimum_gain_s=2.0):
    """Same horizon; include cold cache rebuild, summarization and other overhead."""
    unchanged, compacted = tuple(unchanged), tuple(compacted)
    if not unchanged or len(unchanged) != len(compacted):
        raise ValueError("equal nonempty comparison horizons required")
    for value in (compaction_s, minimum_gain_s):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("invalid cost")
    before = sum(t.seconds() for t in unchanged)
    after = compaction_s + sum(t.seconds() for t in compacted)
    gain = before - after
    return {"unchanged_s": before, "compacted_s": after, "estimated_gain_s": gain,
            "worthwhile": gain > minimum_gain_s, "estimated": True}
