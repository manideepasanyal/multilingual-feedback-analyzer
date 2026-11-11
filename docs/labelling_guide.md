# Labelling guide

This guide defines how to label each message in
`data/labelled/test_set_to_label.csv`. The same definitions go into the LLM
prompt later, so **if a rule is unclear to you, it will be unclear to the
model too**. Note such cases in the `notes` column.

## How to work

1. **Don't open `test_set_sources.csv` while labelling.** It contains the original
   dataset labels, and seeing them would bias you.
2. **Pilot (done):** T001–T030 were labelled first and reviewed; the "Rules from
   the pilot" in each section below came out of that review. Label the rest alone.
3. **Label only rows with `core = yes`** (177 of 300). Rows with `core = no` stay empty.
   In Numbers, hide the others with **Organize → Filter → core is yes**.
   **Don't sort the table:** the row order must stay as it is.
4. Use exactly the lowercase values listed below. A validation script will check them.
5. When unsure, pick the best option **and** write a short reason in `notes`
   (e.g. `sarcasm?`, `topic: pricing vs booking`). These notes later become the
   error analysis.
6. **Self-agreement check:** about a week after finishing, re-label 40 random
   messages without looking at your first labels. Your agreement with yourself
   (Cohen's kappa) is a realistic upper limit for any model.

Saving the file (it must stay a UTF-8 CSV, or the checker can't read it):
- **Numbers:** plain "Save" writes a Numbers file even if the name ends in `.csv`.
  Use **File → Export To → CSV…**, pick Unicode (UTF-8), and replace the original file.
  Numbers also capitalises the first letter you type (`Yes`); turn that off under
  **Settings → Auto-Correction**, or the checker will flag it.
- **Excel:** **File → Save As → CSV UTF-8**, otherwise umlauts (ä, ö, ü) break.

Check your work any time:
`python scripts/check_labels.py`

## Fields

### 1. `is_relevant`: `yes` / `no`

**yes**: a customer or traveller expresses an experience, opinion, question or
request about the travel service (the airline, Deutsche Bahn, a car rental...).

**no**: everything else. In particular:
- news reports and press texts *about* the company (strikes, management, politics)
- unrelated content: adverts, spam, other topics that mention "Bahn" in passing
- crime or politics stories that just happen to take place on a train

Test question: *would the company's customer team want to see this message?*

Rules from the pilot:
- **Whom it's addressed to doesn't matter.** A traveller describing their own
  experience in a discussion thread is relevant, even without `@DB_Bahn`.
- **A shared headline with no words of their own is not relevant:**
  `RT @user: <headline> … URL` → `no`. If they add their own comment, label the comment.
- **The subject doesn't decide relevance.** A news story about free wifi on trains
  is still `no`: nobody describes their own experience or opinion.
- **Jokes count if they say something about the service** ("train completely full…").
  If the train is only the setting and nothing is said about the service → `no`.
- **Strikes:** news about a strike → `no`. A person's opinion about how it affects
  them as a customer (prices, delays) → `yes`. Pure union or pay politics with no
  customer angle ("donation account for the drivers?") → `no`.
- **Replies written by the company** (agent signatures like "/fi", a named customer
  being told the policy) → `no`. The system classifies customer messages only.
- Hint: `Re: <page name>` is a Facebook comment. Under the company's own page
  (`Re: Deutsche Bahn Personenverkehr`) it is often a customer; under a news page
  (`Re: RTL Aktuell`, `Re: tagesschau`) it is often a news discussion.

If `is_relevant = no`: fill only `language`, and leave `topic`, `sentiment` and `urgency` **empty**.

### 2. `language`: ISO 639-1 code

`de`, `en`, or another code (`es`, `fr`, ...). For mixed-language messages, use the
language of most of the text.

### 3. `topic`: what is the message mainly about?

| Value | Includes | Car-rental equivalent |
|---|---|---|
| `pricing` | prices, fees, surcharges, refunds, compensation, vouchers, "too expensive" | rental price, deposit, fuel/insurance fees |
| `vehicle_condition` | cleanliness, comfort, seats, crowding, air-con, wifi, toilets, food on board, broken equipment | dirty/damaged car, wrong car class |
| `delays_pickup` | delays, cancellations, missed connections, waiting times, queues, punctuality | waiting at the counter, late pick-up/drop-off, shuttle |
| `staff_service` | staff behaviour, hotline/chat/social media support, information and announcements | counter staff, customer service |
| `booking` | booking, tickets, seat reservations, app/website, changing or cancelling a booking | reservation, booking changes, online booking |
| `other` | relevant but none of the above: luggage, safety, general praise or criticism, loyalty programmes | — |

**Several topics in one message?** Choose the one that is the **main reason the
customer wrote**: the thing they want fixed or are most upset about.
- "Flight delayed 3h and nobody at the gate told us anything" → the delay
  started it, but the complaint is about missing information → `staff_service`.
  If the text only *reports* the delay → `delays_pickup`.
- "Train cancelled, I want my money back" → the request is about money → `pricing`.
- Pure praise or criticism with no specific subject ("Best airline ever!") → `other`.

Rules from the pilot:
- **Rebooking** after a delay or cancellation → `booking`. The delay or cancellation itself → `delays_pickup`.
- **Can't reach the hotline / stuck in the phone system** → `staff_service`, unless the
  message says what they were trying to do ("trying to book a reward ticket") → that topic.
- **Luggage** (lost, damaged, wrongly tagged) → `other`.
- **Safety:** a hazard that is part of the vehicle (needles or dirt on seats) →
  `vehicle_condition`; a threat from a person (harassment, violence) → `other`.
  Add `safety` to notes either way.

### 4. `sentiment`: the customer's attitude toward the company or service

| Value | Use when |
|---|---|
| `positive` | praise, thanks, satisfaction |
| `negative` | complaint, frustration, criticism, **sarcasm** ("Great, delayed again 🙄") |
| `neutral` | factual questions or requests without emotion, mixed messages with no clear balance |

Mixed messages: label the **dominant** feeling. "Staff were lovely but the 4h delay
ruined my day" → `negative`.

Rules from the pilot:
- **Content, not tone.** Calmly describing bad conditions is still `negative`.
- **A bad event isn't automatically negative.** "Late, but the staff handled it
  brilliantly" → `positive`. "Is my flight still on time?" → `neutral`.
- **Toward the company, not the writer's own mood.** Self-mocking "Cry." about
  nobody sitting next to them, with no criticism of the service → `neutral`.

### 5. `urgency`: how soon does the company need to act?

| Value | Definition | Examples |
|---|---|---|
| `high` | The customer needs help **now**: they are stuck or the trip is happening now or within ~24h, or there is a safety or health issue. | "Stuck at the station, last train cancelled, how do I get home?"; "Flight leaves in 2h and the app won't show my booking" |
| `medium` | A response or action is expected, but it isn't time-critical. | refund or compensation requests, complaints about a past trip that ask for a reply, questions about a future trip |
| `low` | No action needed. | praise, general opinions, venting with no request, jokes |

**Decide with three questions, in order; stop at the first "yes":**
1. Does the writer need help **right now** (stuck, trip happening now or within ~24h,
   safety)? → `high`. An **ongoing disruption that affects them now** counts, even
   without a question ("Rerouted to BWI, trying to figure out how to get out of here"),
   **but only if they still need help**. Informed and calmly waiting ("thanks for the
   update, ready whenever you are") → not `high`.
2. Do they expect a **reply or action** (question, refund, "please get back to me")? → `medium`
3. Otherwise (opinion, praise, joke, venting) → `low`

Clues: present tense and "now / still / stuck / jetzt / heute" point to `high`;
past tense with no request points to `low`.

Note: **negative does not mean high urgency.** "Worst airline, never again" is
`negative` + `low` (nothing to act on). "Can you help me rebook? Thanks!" may be
`neutral` + `high`. Anger doesn't count; only **need and time** do.
Judge only what is in the text; don't imagine missing context.

## Edge cases

| Situation | Rule |
|---|---|
| Message is only `@user` or a link, no content | `is_relevant = no` |
| Text is cut off mid-sentence | Label what is there; add `truncated` to notes |
| Retweet or quote of someone else's experience | Label as if it were a customer message |
| Retweet of a news headline, no own words | `is_relevant = no` |
| Reply in a conversation ("Thanks for the reply…") | Label only what you can see; add `reply` to notes |
| Odd words like "Cancelled Flightled", "Cancelled Flightation" | A preprocessing error in the airline dataset ("cancel" was replaced by "Cancelled Flight"). Label the meaning |
| A person's name in the text | Label normally; add `name` to notes (names are redacted later) |
| Employee or union talking about their job | `is_relevant = no` (not a customer) |
| Question about facts (opening hours, baggage rules) | relevant, `neutral`, usually `low` or `medium` |
| You genuinely cannot decide | Best guess + `unclear` in notes. We'll use these cases for the "needs human review" route in step 5 |

## Invented examples

| Text | is_relevant | topic | sentiment | urgency |
|---|---|---|---|---|
| "@airline 45 min on hold and still no answer. Seriously?" | yes | staff_service | negative | medium |
| "Danke an die freundliche Zugbegleiterin im ICE 578!" | yes | staff_service | positive | low |
| "Mein Anschlusszug ist weg, ich stehe in Fulda. Was jetzt?" | yes | delays_pickup | negative | high |
| "Why is a checked bag $35 now?? Ridiculous" | yes | pricing | negative | low |
| "Kann ich meine Sitzplatzreservierung noch ändern?" | yes | booking | neutral | medium |
| "GDL kündigt neuen Streik ab Montag an" (news headline) | no | | | |
