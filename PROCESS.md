# Connection Rescue — how we got here

A summary of the process so far: the idea, the data, the hubs, the model, the agent and the choices behind them. The individual choices are listed in [`DECISIONS.md`](DECISIONS.md).

## Timeline

| Step | Outcome |
| --- | --- |
| Brainstorm: about 30 ideas in several rounds | Connecting flights chosen |
| Repo forked, app deployed on Render | Placeholder app online |
| First dataset and model at Chicago (2 months) | Model halves the rule's false alarms |
| Full year of data, Newark + Dulles, test on 2026 | Model beats the rule in every month tested |
| Business case drafted; found that Newark's connections are mostly international | Newark dropped |
| Switched hubs to Chicago + Denver | 698,000 connections; business case from about €1.3M to €9.9M a year |
| Built the agent and wired both components into the app | Tool use, guardrails and a rules fallback, tested end to end |
| Reviewed 16 design choices one by one; picked the threshold from a table | Threshold 40%, review band 30–50%, a fourth agent tool to compare costs |
| Tested why Gemini was slow | Newer models busy on free keys; chose 3.8 main with 3.6 as backup |
| Gemini agent live online with the paid key | First real decisions on the website; a borderline overnight case correctly sent to review |

## Choosing the idea

We went for connecting flights because it helps both sides: the airline saves money and passengers get a new plan before they reach the gate.

The brief asks for two AI components from different modules (tabular ML, vision, agentic LLM), chained so that one's output is the next one's input, around one business decision. We brainstormed in several rounds (with Claude's help) and dropped ideas for three recurring reasons:

- **Too common:** churn retention, no-show prediction, support tickets.
- **No ready dataset:** ideas that needed us to collect screenshots, photos or notes by hand, which would not fit our time.
- **Weak business case or risky data:** medical diagnosis, ideas with faces or names in the data.

Along the way we also considered camera traps for wildlife, food-label checking, coffee lots, beer recipes, solar forecasting, hotel overbooking and crowdfunding campaigns. Connecting flights won because the decision is real and frequent, the data is public and free of personal information, and everyone in the room has feared missing a connection.

Three worries came up before committing, and each had an answer:

1. **The data has flights, not connections.** We built the connections from flight pairs (next section).
2. **A simple rule might be as good as a model.** That rule became our baseline, and the model has to beat it.
3. **The euros need assumptions.** They are stated openly in the business case draft.

The two components ended up as **tabular ML** (a risk model) feeding an **agentic LLM** (a Gemini agent with tools).

## The data

The raw data is public, but the dataset the model trains on is one we built: connections, labels and features made from flight records.

**Where it comes from.** The US Department of Transportation's Bureau of Transportation Statistics (BTS) publishes the *Reporting Carrier On-Time Performance* data: one row per US domestic flight, about 600,000 a month, with the airline, flight number, plane registration, airports, scheduled and actual times, delays, cancellations and diversions. Airlines are required to report it. It holds nothing about passengers, so there is no personal data. We downloaded 15 monthly files, January 2025 to March 2026 (about 28–31 MB each).

**What we built from it** (`data_prep/build_connections.py`):

- **Connections.** The data has flights, not passengers. The script pairs each United flight arriving at a hub with United flights leaving the same hub 35 to 120 minutes later, sampling up to three per arrival. Each pair is a connection a passenger could be on.
- **The label.** A connection counts as missed if the inbound flight's real arrival plus 35 minutes (the minimum connection time) is later than the outbound flight's real departure, or if the inbound flight was diverted.
- **The features, without cheating.** The decision is made at the moment the inbound flight takes off, so the model only sees what is known then: its departure delay and taxi time, the scheduled slack, whether the outbound plane's previous flight is late, and how congested the hub is. It never sees the inbound flight's arrival delay or the outbound flight's real departure, which would give the answer away.
- **What we left out:** cancelled flights, arrivals before 05:00, and regional partners flying under another airline code.

The raw files stay out of GitHub (too big). The built dataset (`data/connections.csv.gz`), the trained model and a small demo sample for the app are in the repo.

## Choosing the hubs

We changed hubs twice, and each change came from something the data showed. The final choice, United at Chicago O'Hare and Denver, is where the most passengers change from one domestic flight to another.

**1. Chicago as a first test.** We started with O'Hare, United's large Midwest hub, on two months of data (September–October 2025). It worked: about 50,000 connections, 7% missed, and a first model that caught the same misses as the simple rule with half the false alarms. Adding winter (January–February 2025) barely changed the missed rate (about 7.3%), a first hint that snow is not the main problem.

**2. The Northeast idea.** We worried that a huge hub like Chicago might be unrepresentative and considered Northeast airports instead. JFK and Logan were ruled out because they are mostly start-or-end airports, and connections must be on the same airline to rebook. Within United, the Northeast hubs are Newark and Washington Dulles, so we built Newark + Dulles on a full year, with **Los Angeles as the drift set**: a West Coast airport with different routes and weather.

The data showed something striking: in **May 2025, 27% of Newark connections were missed**, against about 11% normally. That matches Newark's real crisis that spring, with radar and radio outages, runway works and federal flight cuts.

**3. The surprise that changed the plan.** While drafting the business case, a US DOT ticket survey showed that only **4.1% of Newark's domestic boardings are connections**. Newark is United's gateway to Europe, so most people who change planes there are going abroad, and our domestic data cannot see those flights. We were building the product where few passengers could use it.

| United hub | Domestic boardings that are connections (July 2026) |
| --- | --- |
| Denver | 45.8% |
| Chicago O'Hare | 40.3% |
| Washington Dulles | 24.1% |
| Los Angeles | 13.8% |
| Newark | 4.1% |

**4. Chicago + Denver.** We switched to the two hubs where connections matter most and let the storyline follow the data, rather than the other way round. The dataset grew to about 698,000 connections, and the business case from about €1.3 million to about €9.9 million a year, because about 31,400 domestic connecting passengers a day pass through these two hubs. Los Angeles stayed as the drift set: as a mostly start-or-end airport with longer flights, it is clearly different from what the model learned.

## Seasons and testing

The model trains on all of 2025 and is tested on January–March 2026, so the model has seen every season and is tested on genuinely future data, the way the airline would use it.

**Why.** Our first test covered only two weeks of October, which felt too thin. From our past projects we also knew the seasonal trap: a model trained on one part of the year and tested on another can be badly off. Two choices protect against it:

- **A full year of training,** so summer storms, winter and the holidays are all seen.
- **No month or date among the features.** The model reads the conditions of the day (delays, slack, congestion), not the calendar, so a storm shows up in its inputs whenever it happens.

**What the data showed about seasons.** Summer thunderstorms hurt more than snow: both hubs peaked in June–July 2025 (Denver 13.1%, Chicago 12.6% of connections missed in July), while Denver's winter months were among its calmest (6–8%). Chicago also rose in November–December 2025 and March 2026.

**How the model held up**, month by month on the test (AUC: how well it ranks risky connections above safe ones, 1 = perfect):

| Hub | Month | Real missed rate | Model's average predicted risk | Model AUC | Rule AUC |
| --- | --- | --- | --- | --- | --- |
| Denver | Jan 2026 | 6.4% | 7.4% | 0.985 | 0.965 |
| Denver | Feb 2026 | 6.9% | 8.3% | 0.983 | 0.960 |
| Denver | Mar 2026 | 7.8% | 9.2% | 0.972 | 0.954 |
| Chicago | Jan 2026 | 10.2% | 9.9% | 0.952 | 0.920 |
| Chicago | Feb 2026 | 7.0% | 6.4% | 0.962 | 0.930 |
| Chicago | Mar 2026 | 12.3% | 11.4% | 0.937 | 0.911 |

The model beat the rule in all six hub-months. Its probabilities track reality closely: slightly cautious at Denver (about 1 point too high) and slightly low at Chicago (under 1 point).

## The model and the threshold

The model (gradient boosting, from scikit-learn) beats the simple rule, and at a 40% threshold it beats it on both counts: more misses caught and half the false alarms.

**The baseline.** The rule a desk could apply by hand: flag a connection if *scheduled connection time − inbound departure delay − 35 minutes* is below zero. It is already good (AUC 0.938), because the departure delay explains most of the risk. Our model adds what the rule cannot see, such as whether the connecting plane is itself late and how congested the hub is. We also tried logistic regression; gradient boosting ranked better (average precision 0.841 against 0.789).

**Choosing the threshold with numbers.** At 50% the model caught slightly fewer misses than the rule, so instead of keeping the default we compared thresholds (`data_prep/threshold_table.py`). Per 1,000 connections, with 84 real misses:

| Threshold | Misses caught | False alarms | Value a year |
| --- | --- | --- | --- |
| Simple rule | 64.3 | 37.4 | €7.81M |
| 35% | 66.9 | 23.0 | €9.86M |
| **40% (chosen)** | **65.3** | **19.1** | **€9.99M** |
| 45% | 63.5 | 16.0 | €9.99M |
| 50% | 61.4 | 13.5 | €9.89M |

The value peaks at 40–45%, right next to the **37% break-even** that our cost assumptions predict (acting early pays off above that risk). Theory and data agree, which is a good sign the assumptions hang together.

**The review band** moved from 30–70% to 30–50%, centred on the threshold. It now covers 2.1% of connections, at most about 650 cases a day across both hubs, and probably far fewer, because real passengers miss less often than our flight pairs.

## The agent

The agent is one Gemini model with four tools. It decides keep, rebook or overnight, and writes the passenger message; testing shaped it as much as the design did.

**How it works.** The risk model's output (risk, estimated arrival, minutes to spare) goes to the agent, which calls its tools in the order it chooses:

1. `rebooking_policy`: read the rules (35-minute minimum, rebook the same day if possible, otherwise overnight with a hotel).
2. `compare_costs`: the expected cost of keeping the booking against acting now, for this passenger's risk, using the business case's numbers.
3. `find_next_flights`: search the real United schedule for later flights to the same destination.
4. `submit_decision`: hand in the decision in a fixed format.

The desk picks a connection from a list rather than typing it, because the airline's systems already know every flight. Safe connections (risk under 20% with time to spare) skip the agent to save cost.

**Guardrails we added after tests caught problems:**

- A connection with **−33 minutes to spare but only 15% risk** (its connecting plane was late too) got a "you're on track" message. Now anything without time to spare goes to the agent.
- A simulated run **rebooked a passenger onto the flight they were missing.** Now the search never offers that flight, and any decision on a flight not in the schedule goes to review.

**Getting Gemini to answer.** The first real runs all failed: Google answered *503, model in high demand* and *504, deadline exceeded*, and our rules fallback stepped in each time, which proved the safety net works. A small diagnostic script (`data_prep/check_gemini.py`) showed why: on a free key the newest models (3.8 and 3.7 Flash) were overloaded and only 3.6 Flash answered, while on the paid key all three answered in 2–4 seconds. We chose 3.8 as the main model with 3.6 as backup, one retry before switching, and a 60-second limit; the website uses the paid key. The `.env.example` file tells anyone on a free key, such as a grader, to switch to 3.6 for speed.

## First real decisions

The first version works end to end online, and its first real cases could already serve as the normal case and the review case for the presentation.

| Case | Risk | Decision | Outcome |
| --- | --- | --- | --- |
| Denver, UA1607 from Indianapolis left 52 min late; connection to Columbus at 10:05 | 73% | Rebook on UA423 at 18:10 | Handled automatically; clear message; €0.0054; 23 s |
| Chicago, UA706 from Las Vegas left 42 min late; connection to Newark at 21:29 | 44% | Overnight, UA1658 at 06:05 next day | Sent to review: model unsure and overnight; €0.0054; 32 s |

Findings so far:

- **The review rule does its job.** The Chicago passenger was 4 minutes short of the minimum connection time, a gap a plane often makes up in the air. The agent went straight to the most expensive option (a hotel night) while the passenger still had a 56% chance of making it, and the review rule stopped that decision from going out automatically. Our cost tool said "act now" because 44% is above the 37% break-even, but those costs assume a cheap rebooking, not a hotel. A future option could be "keep the booking, with an overnight plan ready".
- **The rebooked flight can be hours later** (UA423 left eight hours after the missed one), because the schedule only covers United's own flights, not partner airlines.
- **Answers take 20–30 seconds** with the model's default thinking, because the agent makes about four round trips to Gemini. Fine for a desk tool, slow for a live demo; a lower thinking level is a one-line change if we need it.

## Sources

- [US DOT Bureau of Transportation Statistics: Airline On-Time Performance data](https://www.transtats.bts.gov/DatabaseInfo.asp?QO_VQ=EFD) and the [monthly download files](https://transtats.bts.gov/PREZIP/), January 2025 to March 2026
- [DWU Consulting: U.S. airport connecting passengers, July 2026 (US DOT DB1C ticket survey)](https://dwuconsulting.com/reports/db1c/2026-07/db1c-2026-07.pdf)
- [Yahoo News: Newark Airport faces another radar outage (May 2025)](https://www.yahoo.com/news/newark-airport-faces-another-radar-175030783.html)
- [ABC7 New York: FAA cuts flights in and out of Newark airport (May 2025)](https://abc7ny.com/post/faa-extends-flight-limits-newark-airport-june-because-controller-shortage-tech-issues/16496478/)
- [CNN Money / PR Newswire: United's ConnectionSaver (2019)](https://money.cnn.com/news/newsfeeds/articles/prnewswire/CG77384.htm)
- [Google Cloud: Gemini pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing)
- Our own files: [`DECISIONS.md`](DECISIONS.md) (every choice), the business case draft, `eval/component_a_metrics.csv`, `eval/component_a_by_month.csv`, `eval/threshold_table.csv`
