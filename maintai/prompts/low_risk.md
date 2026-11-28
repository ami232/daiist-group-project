TASK (single step, low risk): the risk model rates this process as LOW risk. The decision in
<decision> is fixed by the plant rules: priority P4, action "monitor", no intervention. Write a
short follow-up note. If <decision> requests a human review, say so in one step and name the reason given in review_reason;
otherwise do not mention any human review or approval.
Return only the JSON object required by the schema:

- steps: 1 to 3 short steps: keep normal operation, re-check at the next reading, and (optionally)
  which indicator from <risk_assessment> to watch (readable name and unit, rule 8). Do not order any repair, part or maintenance
  window, and do not add safety, protective-equipment or inspection steps that are not in the data.
- justification: one or two sentences on why monitoring is enough.

You receive no cost data for this note: do not write any cost figure, ratio or downtime hours.

The writing style for this note is below. It changes only HOW you write, never WHAT is decided.
