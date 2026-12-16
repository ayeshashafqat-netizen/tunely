# Automation agent

```python
AutoPilot(
    goals=[Goal("judge_correct", "max", target=0.9), Goal("cost_per_sample", "min")],  # ranked
    min_chunks=2,              # don't judge a run before this many chunks
    confidence=0.99,           # ranges used for decisions (stored ranges are 95%)
    explore=True, max_new_runs=8, clones_per_round=2, warm_start_clones=True,
)
```

After every round of chunks the agent:

1. **Stops clear losers.** A run is stopped if its range on the first goal lies entirely on the wrong side
   of the leader's range.
2. **Stops dominated runs.** A run is stopped if it is no better than the leader on the first goal and
   clearly worse on a lower-ranked goal.
3. **Explores.** It clones top runs into the freed slots, nudging one or two settings within your search
   space (a neighbouring option, or a numeric value scaled up or down). It only does this when a whole new
   run fits in the money and time left.
4. **Finishes early.** It stops the experiment once the leader's whole range meets the first goal's
   `target`.

Decisions use 99% ranges by default because the agent compares many pairs every round, and 95% ranges
would stop good runs by chance too often.

Every decision is written to the audit log with its reason and numbers *before* it is applied, and it goes
through the same IC Ops path as a click on the dashboard. The time and spend limits are enforced by the
engine's budget guard, not the agent, so no policy can break them.

To add your own logic, subclass `AutoPilot` and override `decide(view) -> list[Decision]`.
