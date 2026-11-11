import pytest

from feedback_analyzer.labels import Topic
from feedback_analyzer.sources import (
    clean_text,
    load_airline,
    load_germeval,
    looks_like_customer_message,
    weak_topic,
)


class TestCleanText:
    def test_masks_private_handles_but_keeps_company_accounts(self):
        assert clean_text("@united thanks @JaneDoe99!") == "@united thanks @user!"

    def test_company_handles_are_case_insensitive(self):
        assert clean_text("@DB_Bahn hallo") == "@DB_Bahn hallo"

    def test_replaces_links(self):
        assert clean_text("see https://t.co/abc123 now") == "see URL now"

    def test_collapses_whitespace_and_newlines(self):
        assert clean_text("a\n\n  b\tc") == "a b c"


class TestWeakTopic:
    @pytest.mark.parametrize("language, category, text, expected", [
        ("en", "Late Flight", "2 hours late again", Topic.DELAYS_PICKUP),
        ("en", "Customer Service Issue", "on hold forever", Topic.STAFF_SERVICE),
        ("en", "Late Flight", "late, and a $50 fee on top", Topic.PRICING),
        ("en", "", "love the new seats", Topic.OTHER),
        ("en", "Lost Luggage", "where is my bag", Topic.OTHER),
        ("de", "Allgemein:neutral Zugfahrt:negative", "Zug fällt aus", Topic.DELAYS_PICKUP),
        ("de", "Ticketkauf:negative", "Automat kaputt", Topic.BOOKING),
        ("de", "Allgemein:negative", "Viel zu teuer!", Topic.PRICING),
        ("de", "Allgemein:neutral", "Bahn fahren", Topic.OTHER),
    ])
    def test_mapping(self, language, category, text, expected):
        assert weak_topic(language, category, text) == expected


def test_load_germeval_parses_tsv_and_hides_urls(tmp_path):
    path = tmp_path / "sample.tsv"
    path.write_text(
        "http://twitter.com/someone/1\tZug @someone zu spät\ttrue\tnegative\tZugfahrt:negative \t\n"
        "http://example.com/x\tSchuhe kaufen\tfalse\tneutral\t\t\n",
        encoding="utf-8",
    )
    df = load_germeval(path, split="test_syn")

    assert list(df["row_id"]) == ["germeval_test_syn:0", "germeval_test_syn:1"]
    assert list(df["orig_relevant"]) == [True, False]
    assert df.loc[0, "text"] == "Zug @user zu spät"
    assert df.loc[0, "orig_category"] == "Zugfahrt:negative"
    assert "twitter.com/someone" not in df.to_string()  # author URL is dropped


def test_load_airline_keeps_only_needed_columns(tmp_path):
    path = tmp_path / "Tweets.csv"
    path.write_text(
        "tweet_id,airline_sentiment,negativereason,name,text\n"
        "123,negative,Late Flight,jdoe,@united late again\n",
        encoding="utf-8",
    )
    df = load_airline(path)

    assert df.loc[0, "row_id"] == "airline:0"
    assert df.loc[0, "orig_category"] == "Late Flight"
    assert "jdoe" not in df.to_string()  # user name is dropped


class TestLooksLikeCustomerMessage:
    @pytest.mark.parametrize("text", [
        "@DB_Bahn Ich habe meine Brille im Zug vergessen",
        "Mein Zug ist schon wieder zu spät",
        "@db_info wann fährt der nächste ICE?",
    ])
    def test_accepts_personal_or_addressed_messages(self, text):
        assert looks_like_customer_message(text)

    @pytest.mark.parametrize("text", [
        "GDL kündigt Streik ab Montag an URL",          # news, no first person
        "RT @user: Ich sitze im Zug und es ist voll",   # retweet of someone else
        '"RT @user: ""Bitte die Türen freimachen!"""',  # quoted retweet
        "Ich " + "x" * 400,                             # too long: article snippet
    ])
    def test_rejects_news_retweets_and_long_texts(self, text):
        assert not looks_like_customer_message(text)
