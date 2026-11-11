# Labelled test set

| File | Content |
|---|---|
| `test_set_to_label.csv` | 300 messages (180 German, 120 English) with hand labels, following [the labelling guide](../../docs/labelling_guide.md) |
| `test_set_sources.csv` | Origin of each message and its original dataset labels (kept separate to avoid biasing the labeller) |

Built in two steps, both with a fixed seed:
1. `scripts/build_test_sample.py`: T001–T240, stratified by weak topic and sentiment.
2. `scripts/add_german_topup.py`: T241–T300, 60 extra German messages. The pilot
   (T001–T030) showed that 9 of 14 German messages were news or unrelated
   threads, so the top-up draws only texts that look like customer messages
   (first person or addressed to `@DB_Bahn`), 10 per weak topic.

3. `scripts/select_core_subset.py`: marks a balanced **core subset** of 177
   messages (95 German, 82 English) in the `core` column, to keep the labelling
   effort manageable. Every sampling group keeps at least 2 messages; the pilot
   rows are always included. Evaluation uses the labelled core rows; per-group
   results therefore have wide confidence intervals.

Names of private persons that appeared inside message texts (3 messages, found
by a pattern search for greetings, titles and sign-offs plus manual review)
were replaced with `[NAME]` in `test_set_to_label.csv`. Public figures in news
texts were left as they are.

Text was cleaned:
links replaced with `URL`, private @handles replaced with `@user`,
author names and original ids removed.

## Sources and licence

- German: **GermEval 2017**, Deutsche Bahn customer feedback (Wojatzki et al., 2017),
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/),
  via [uhhlt/GermEval2017](https://huggingface.co/datasets/uhhlt/GermEval2017).
- English: **Twitter US Airline Sentiment** (CrowdFlower / Figure Eight "Data for Everyone"),
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/),
  via [osanseviero/twitter-airline-sentiment](https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment).

The files in this folder are adapted from these sources and are shared under
**CC BY-NC-SA 4.0**: non-commercial use only, with attribution, and adaptations
must use the same licence.
