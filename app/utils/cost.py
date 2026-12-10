from __future__ import annotations

from dataclasses import dataclass, field


# Approximate USD per 1M tokens for quick live session budgeting.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-flash-lite-latest": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.0-flash-lite": (0.075, 0.30),
    "gemini-2.0-flash": (0.10, 0.40),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
}


@dataclass
class UsageStats:
    calls: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    estimated_usd: float = 0.0
    latencies_ms: list[float] = field(default_factory=list)

    def record(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        cached_tokens: int = 0,
    ) -> float:
        self.calls += 1
        self.input_tokens += max(0, input_tokens)
        self.cached_tokens += max(0, cached_tokens)
        self.output_tokens += max(0, output_tokens)
        self.latencies_ms.append(latency_ms)

        in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.15, 0.60))
        billable_in = max(0, input_tokens - cached_tokens) + (0.25 * cached_tokens)
        cost = (billable_in / 1_000_000.0) * in_price + (output_tokens / 1_000_000.0) * out_price
        self.estimated_usd += cost
        return cost

    @property
    def avg_latency_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        return sum(self.latencies_ms) / len(self.latencies_ms)


class SessionCostTracker:
    """Tracks vision extraction and commentary LLM costs separately."""

    def __init__(self) -> None:
        self.vision = UsageStats()
        self.commentary = UsageStats()

    @property
    def total_usd(self) -> float:
        return self.vision.estimated_usd + self.commentary.estimated_usd

    def summary_line(self) -> str:
        return (
            f"Vision calls={self.vision.calls} (avg {self.vision.avg_latency_ms:.0f}ms) | "
            f"Comm calls={self.commentary.calls} (avg {self.commentary.avg_latency_ms:.0f}ms) | "
            f"Est cost=${self.total_usd:.4f}"
        )
