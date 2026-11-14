# Error analysis

Main configuration: Claude Haiku 5.5, few-shot prompt v2, effort low. 94 of 177
messages have at least one field that differs from my label (strict: relevance,
topic, sentiment and urgency must all match). Per field: relevance 21 of 177,
topic 46 of 119, sentiment 18 of 119, urgency 46 of 119 relevant messages.

Each pattern below is judged as **model error**, **label error** (my label breaks
my own guide) or **ambiguous** (the guide allows both answers). Label noise is
measured separately with a blind re-labelling of 40 messages (section 6).

## 1. Relevance: too inclusive on German messages (19 "no" → "yes")

Almost all from the German top-up, where every text is first-person or
addressed to @DB_Bahn.

| msg | Text (shortened) | Verdict |
|---|---|---|
| T257 | Classifieds post asking someone for a train ticket | model error: not feedback to the company |
| T277 | Complaint about Deutsche Telekom that mentions the railway | model error: wrong company |
| T246 | Joke about someone on the train using a Discman | model error: train is only the setting |
| T276 | Complaint to @DB_Bahn that the driver skipped an announcement | label error: clearly relevant under the guide |
| T298 | "S-Bahn +8, I'll enjoy 20 more minutes in Porz-Wahn" | label error: sarcastic delay report |

Mixed: some real model errors on texts that merely look personal, and several
inconsistent labels of mine. The blind re-labelling will show the balance.

## 2. Urgency: the model rarely says "high" (22 high → medium, 7 high → low)

| msg | Text (shortened) | Verdict |
|---|---|---|
| T034 | "cut it. Put me on a flt tomorrow." | model error: trip within 24 hours |
| T036 | "WHAT IF I don't have the ticket anymore?? printing no longer possible!" | model error: urgent, trip implied |
| T019 | Sister's Wednesday flight cancelled and rescheduled. "Why?" | ambiguous: already rebooked, date unclear |
| T023 | "my friend lost luggage on flight 1547. What to do?" | ambiguous: needs help, but not stuck |

Likely contributor: the few-shot examples. 7 of the 10 relevant examples are
low or medium urgency, and the zero-shot prompt scores urgency **+0.095 macro-F1
higher** (paired 95% interval +0.032 to +0.167): the examples seem to pull the
model towards low and medium. The "within ~24 hours" rule also needs a date the
text rarely gives.

## 3. Topic: several topics in one message

Most confusions are between staff_service, delays_pickup, other and pricing when
a message touches more than one:

| msg | Text (shortened) | Mine → model | Verdict |
|---|---|---|---|
| T161 | "stuck here for 13 hours, no one is helping" | staff_service → delays_pickup | ambiguous: both are named |
| T062 | 3h delay, bags at the wrong airport, "$35 to deliver them?" | delays_pickup → pricing | ambiguous: the punchline is the fee |
| T167 | "Your new mileage policy is awful" | staff_service → other | label error: the guide puts loyalty programmes under other |
| T096 | Trying to sort out missing air-miles for days | staff_service → other | label error, same rule |
| T134 | "didn't honor my $100 credit" | staff_service → pricing | ambiguous, leaning model: the complaint is about money |

pricing has the lowest precision (0.36): the model picks it whenever money is
mentioned, even when money is a side detail. With 7 pricing examples in the test
set, this class is also the least reliable to measure.

## 4. Sentiment: polite complaints read as neutral (10 negative → neutral)

| msg | Text (shortened) | Verdict |
|---|---|---|
| T213 | "please fix your mobile and desktop site to allow Canadians to select a passenger … Thanks." | model error: polite tone, but a complaint ("content, not tone") |
| T034 | "cut it. Put me on a flt tomorrow." | ambiguous: terse request |
| T216 | Flight cancelled, stranded, waiting 2 hours … "Shout out to diligent agents." | ambiguous: genuinely mixed |

## 5. Data quality

- T196 contains broken characters (`�`) from the source dataset. Both the model
  and I had to guess at the missing words.
- The airline dataset's "Cancelled Flight" replacement ("Cancelled Flightled") is
  handled by a prompt note; no errors traced to it.

## 6. Label noise (blind re-labelling)

40 messages (25 where the model disagreed with my label, 15 where it agreed as a
control), shuffled under new ids and re-labelled one week later without seeing my
old labels or the model's answers. Scored with `python scripts/score_relabel.py`.

| Field | Self-agreement, all 40 | Cohen's kappa | Self-agreement, control 15 | Model vs my labels, all 177 (kappa) |
|---|---|---|---|---|
| relevance | 90% | 0.62 | 93% | 0.71 |
| topic | 57% | 0.49 | 80% | 0.56 |
| sentiment | 78% | 0.61 | 87% | 0.69 |
| urgency | 62% | 0.48 | 73% | 0.48 |

- I changed at least one label on **72%** of the disagreement messages, but also
  on **40%** of the control messages: there is substantial noise even where the
  model and I originally agreed.
- Where my old label and the model differed, my new label sided with **my old
  label 43%**, **the model 39%** and **neither 17%** of the time. Roughly half of
  the measured "model errors" are not clear model errors.
- The model agrees with my labels about as well as I agree with myself (kappa 0.48
  to 0.71 vs 0.48 to 0.62). The 40 messages were chosen to include many hard cases,
  so my self-agreement on a random sample would be higher; with n = 40 these are
  rough estimates.

**Conclusion:** topic and urgency are partly ambiguous under the current guide, and
my single-annotator labels are noisy. The reported scores are a lower bound on
the model's real quality, and further gains need a sharper guide (or a second
annotator and adjudication) as much as a better prompt.

## What I would change next, and how to do it honestly

1. **Urgency:** rebalance the few-shot examples or drop them for urgency; add
   examples where "tomorrow" or "today" makes it high.
2. **Topic tie-breaks:** add two worked examples for "money mentioned as a side
   detail" and "delay + no help".
3. **Relevance:** add a negative example of a first-person text about another
   company or a classifieds post.
4. **Route unstable answers to people** instead of low self-confidence (see the
   evaluation report, section 4).

All of these are tuned by looking at these 177 messages, so re-scoring them on
the same messages would overstate the gain. The honest way is to label a fresh
held-out set (or split the current one into development and test parts) before
tuning, and report the final numbers only on messages the prompt changes never saw.
