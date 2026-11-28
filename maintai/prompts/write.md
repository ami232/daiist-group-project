TASK (step 3 of 3, write): the decision in <decision> is FINAL. Do not change or question the
priority, action, failure mode, parts, window or review request; only write the text of the work
order around it. Return only the JSON object required by the schema:

- steps: between 1 and 8 short, concrete steps a technician can follow, in order.
- justification: why this order, in at most 4 sentences.

You may mention part ids, part names, window ids and start times only if they are in <decision>
or <tool_results>. When <decision> requests a human review, say that a person must review the order and name the
reason given in review_reason. Do not say that the supervisor or a plant policy requires it unless
review_reason says so: the supervisor-approval policy applies only to P1 orders. When <decision> does
not request a human review (requires_human_review is false), do not mention any human review,
approval or sign-off. Never write money amounts.

The writing style for this order is below. It changes only HOW you write (order of sections,
length, emphasis), never WHAT is decided.
