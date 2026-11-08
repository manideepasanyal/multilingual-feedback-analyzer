# Labelled test set

| File | Content |
|---|---|
| `test_set_to_label.csv` | 240 messages (120 German, 120 English) with hand labels, following [the labelling guide](../../docs/labelling_guide.md) |
| `test_set_sources.csv` | Origin of each message and its original dataset labels (kept separate to avoid biasing the labeller) |

Built by `scripts/build_test_sample.py` (fixed seed). Text was cleaned:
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
