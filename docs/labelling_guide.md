# Labelling guide

This guide defines how to label each message in
`data/labelled/test_set_to_label.csv`. The same definitions go into the LLM
prompt later, so **if a rule is unclear to you, it will be unclear to the
model too**. Note such cases in the `notes` column.

## How to work

1. **Don't open `test_set_sources.csv` while labelling.** It contains the original
   dataset labels, and seeing them would bias you.
2. **Pilot first:** label T001–T030, then stop. We review the hard cases together
   and sharpen this guide before you label the rest.
3. Use exactly the lowercase values listed below. A validation script will check them.
4. When unsure, pick the best option **and** write a short reason in `notes`
   (e.g. `sarcasm?`, `topic: pricing vs booking`). These notes later become the
   error analysis.
5. **Self-agreement check:** about a week after finishing, re-label 40 random
   messages without looking at your first labels. Your agreement with yourself
   (Cohen's kappa) is a realistic upper limit for any model.

Editing tip: Excel can break umlauts (ä, ö, ü) when saving. Use
**File → Save As → CSV UTF-8**, or use Google Sheets / LibreOffice and export as CSV.

## Fields

### 1. `is_relevant`: `yes` / `no`

**yes**: a customer or traveller expresses an experience, opinion, question or
request about the travel service (the airline, Deutsche Bahn, a car rental...).

**no**: everything else. In particular:
- news reports and press texts *about* the company (strikes, management, politics)
- unrelated content: adverts, spam, other topics that mention "Bahn" in passing
- crime or politics stories that just happen to take place on a train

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

### 4. `sentiment`: the customer's attitude toward the company or service

| Value | Use when |
|---|---|
| `positive` | praise, thanks, satisfaction |
| `negative` | complaint, frustration, criticism, **sarcasm** ("Great, delayed again 🙄") |
| `neutral` | factual questions or requests without emotion, mixed messages with no clear balance |

Mixed messages: label the **dominant** feeling. "Staff were lovely but the 4h delay
ruined my day" → `negative`.

### 5. `urgency`: how soon does the company need to act?

| Value | Definition | Examples |
|---|---|---|
| `high` | The customer needs help **now**: they are stuck or the trip is happening now or within ~24h, or there is a safety or health issue. | "Stuck at the station, last train cancelled, how do I get home?"; "Flight leaves in 2h and the app won't show my booking" |
| `medium` | A response or action is expected, but it isn't time-critical. | refund or compensation requests, complaints about a past trip that ask for a reply, questions about a future trip |
| `low` | No action needed. | praise, general opinions, venting with no request, jokes |

Note: **negative does not mean high urgency.** "Worst airline, never again" is
`negative` + `low` (nothing to act on). "Can you help me rebook? Thanks!" may be
`neutral` + `high`.

## Edge cases

| Situation | Rule |
|---|---|
| Message is only `@user` or a link, no content | `is_relevant = no` |
| Text is cut off mid-sentence | Label what is there; add `truncated` to notes |
| Retweet or quote of someone else's experience | Label as if it were a customer message |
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
