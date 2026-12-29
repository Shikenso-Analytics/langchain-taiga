"""``search_entities_tool`` on projects larger than one page: fast, and never quietly incomplete.

A ticket that is missed without a word is worse than a slow search, because a script that finds
nothing files the ticket again. So every shortcut here has a test that a row still arrives, and
every way to stop early has one that the answer says so.
"""

import asyncio
import json
import random
import re
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
import requests
from langchain_core.messages import AIMessage
from taiga.exceptions import TaigaRestException

from langchain_taiga.tools import taiga_tools
from langchain_taiga.tools.taiga_tools import search_entities_tool
from tests.unit_tests import fake_taiga_lists
from tests.unit_tests.fake_taiga_lists import FakeResponse, FakeTaigaLists, Row
from tests.unit_tests.test_search_entities_tool import (  # noqa: F401 - fake_search_env is a fixture
    _FakeProject,
    _LLMMustNotRun,
    _patch_llm,
    fake_search_env,
)
from tests.unit_tests.test_store_contract import pg_dsn  # noqa: F401 - fixture

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.fixture
def taiga(fake_search_env, monkeypatch):  # noqa: F811 - the imported fixture
    """``taiga(rows)`` serves those rows as the project's list and returns the fake server."""
    monkeypatch.setattr(taiga_tools, "small_llm", _LLMMustNotRun())

    def serve(rows, **kwargs):
        project = _FakeProject(rows)
        project.requester = FakeTaigaLists(rows, **kwargs)
        monkeypatch.setattr(taiga_tools, "get_project", lambda slug: project)
        return project.requester

    return serve


def _search(**kwargs):
    if "subject" not in kwargs:
        kwargs.setdefault("query", "all")
    return json.loads(search_entities_tool.invoke({"project_slug": "p", "entity_type": "issue", **kwargs}))


def _refs(out):
    return [match["ref"] for match in out["matches"]]


def _rows(count, step=timedelta(minutes=1), **attributes):
    """Newest first, as Taiga lists issues."""
    return [Row(ref, f"ticket {ref}", START + step * ref, **attributes) for ref in range(count, 0, -1)]


# -- subject: narrowed by Taiga's own search, decided by the exact comparison -----------------------


def test_an_exact_subject_is_one_narrow_request(taiga):
    server = taiga(_rows(5) + [Row(77, "team_a/2026/job_1"), Row(78, "team_a/2026/job_10")])

    assert _refs(_search(subject="team_a/2026/job_1")) == [77]
    assert server.asked == [{"project": 1, "q": '"team_a/2026/job_1"'}]


@pytest.mark.parametrize(
    "subject, words",
    [
        ("team_a/2026/job_3_4", '"team_a/2026/job_3_4"'),
        # Taiga reads bare and / or / not as operators; quoted they are words.
        ("Login does not work", '"Login" "does" "not" "work"'),
        # It deletes apostrophes and backslashes, and a double quote would end the word.
        ('Can\'t open C:\\temp "now" please', '"open" "please"'),
        # Postgres reads <...> as a tag, across blanks and into the description behind the subject.
        ("Rows a <b c> d", '"Rows" "a"'),
        ("foo..<b> bar", None),
        ('foo "a<b" bar', '"foo"'),
        # Postgres reads ~a differently at the start of a query than after a blank.
        ("^ ~abc", None),
        # Entities and protocols become no searchable word at all.
        ("&amp; https://example.com/x done", '"done"'),
        ("https://example.com/x", None),
        # A no-break space separates words for Python, not for Postgres.
        ("foo..\u00a0bar", None),
        ("Größe prüfen", None),
        ("--- ()", None),
        ("[api] fix: upload (again)", '"upload"'),
        # What follows a stop is read differently before a blank and before a no-break space, and
        # the subject is compared without the blanks around it.
        ("dir/..", None),
        # Postgres drops very long words.
        ("x" * 201, None),
        ("x" * 201 + " end", '"end"'),
        (" ".join(f"w{n}" for n in range(12)), " ".join(f'"w{n}"' for n in range(8))),
    ],
)
def test_only_words_that_postgres_reads_the_same_everywhere_narrow_the_search(taiga, subject, words):
    server = taiga([Row(1, subject), Row(2, "something else")])

    assert _refs(_search(subject=subject)) == [1]
    assert server.asked == [{"project": 1, **({"q": words} if words else {})}]


def test_a_subject_without_a_usable_word_is_found_on_a_later_page(taiga):
    server = taiga(_rows(25) + [Row(99, "---", START)], max_page_size=10)

    assert _refs(_search(subject="---")) == [99]
    assert len(server.queries) > 1


_NASTY = (
    "a B 1 0 _ . .. / : - -- , ; ( ) e E5 x www .com .html @ + ~ http 2026 & # = ? % ' \" \\ < <b > </b> <!-- --> "
    "and or not | ! * :* 1.5e3 -5 foo /etc/x.txt x/y a.b/c :// https://x.de &amp; &#65; é ß İ ı 日本 \u200b \u00a0 \u3000 – 😀 [ ]"
).split(" ") + [" "] * 25


def test_postgres_always_finds_the_row_the_narrowing_words_came_from(pg_dsn):  # noqa: F811
    """The one thing the exact comparison cannot repair is a row Taiga's search leaves out, and only
    Postgres itself knows how it cuts a text into words. So: random nasty subjects, Taiga's own
    expression (subject, tags, ref and description in one vector), and not one miss."""
    asyncpg = pytest.importorskip("asyncpg")
    rng = random.Random(7)
    cases = []
    while len(cases) < 20_000:
        stored = "".join(rng.choices(_NASTY, k=rng.randint(1, 10)))  # may begin and end with any blank
        subject = stored.strip()
        words = taiga_tools._narrowing_words(subject) if subject else None
        if words:
            # What Taiga's to_tsquery makes of double-quoted words.
            tsquery = " & ".join(f"'{word}'" for word in re.findall(r'"([^"]+)"', words))
            behind = "".join(rng.choices(_NASTY, k=rng.randint(0, 12)))
            cases.append((stored, f"{stored} tag 12 {behind}", tsquery))

    async def missed():
        connection = await asyncpg.connect(pg_dsn)
        try:
            return await connection.fetch(
                "SELECT t.subject FROM unnest($1::text[], $2::text[], $3::text[]) AS t(subject, document, words)"
                " WHERE NOT to_tsvector('simple', t.document) @@ to_tsquery('simple', t.words)",
                *(list(column) for column in zip(*cases)),
            )
        finally:
            await connection.close()

    assert [row["subject"] for row in asyncio.run(missed())] == []


# -- paging -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("entity_type", ["issue", "userstory", "task", "epic"])
def test_every_row_of_every_page_arrives_once(taiga, entity_type):
    """Also: the server may allow smaller pages than asked for, which must not end the search."""
    server = taiga(_rows(47), max_page_size=10)

    out = _search(entity_type=entity_type)

    assert sorted(_refs(out)) == list(range(1, 48))
    assert out["truncated"] is False
    assert {query["page_size"] for query in server.queries} == {1000}


def test_epics_are_walked_in_their_own_order(taiga):
    """They have an order set by hand and no other, so a walk by date would refuse or skip them."""
    rows = _rows(47)
    random.Random(3).shuffle(rows)
    taiga(rows, max_page_size=10)

    assert _refs(_search(entity_type="epic")) == [row.ref for row in rows]


def test_one_page_keeps_taigas_own_order(taiga):
    rows = [Row(ref, created=START + timedelta(days=ref)) for ref in (2, 9, 4)]
    server = taiga(rows)

    assert _refs(_search(entity_type="userstory")) == [2, 9, 4]
    assert server.asked == [{"project": 1}]


@pytest.mark.parametrize("entity_type", ["issue", "userstory", "task"])
def test_rows_that_leave_during_the_search_push_no_other_row_out(taiga, entity_type):
    """With page numbers, a ticket closed on a page already read moves every later row up by one, and
    the first row of the next page is never seen. The search walks by creation date instead."""
    rows = _rows(60)
    server = taiga(rows, max_page_size=10)

    def close_one(number):
        if number > 1:
            del rows[0]

    server.before_request = close_one
    out = _search(entity_type=entity_type)

    survivors = {row.ref for row in rows}
    assert len(survivors) < 60
    assert survivors <= set(_refs(out))


@pytest.mark.parametrize("entity_type", ["issue", "epic"])
def test_page_numbers_lose_no_row_either(taiga, entity_type):
    """Tickets of one moment, and epics always, can only be read by page number."""
    rows = [Row(ref, created=START) for ref in range(60, 0, -1)]
    server = taiga(rows, max_page_size=10)

    def close_one(number):
        if number % 3 == 0:
            del rows[0]

    server.before_request = close_one
    out = _search(entity_type=entity_type)

    survivors = {row.ref for row in rows}
    assert len(survivors) < 60
    assert survivors <= set(_refs(out))


def test_control_page_numbers_would_lose_a_row(taiga):
    """The fake really has the fault the test above is about."""
    rows = _rows(30)
    server = taiga(rows, max_page_size=10)
    first = server.get("issues", {"page_size": 10}).json()
    del rows[0]
    second = server.get("issues", {"page_size": 10, "page": 2}).json()

    assert 20 not in {row["ref"] for row in first + second}


def test_a_ticket_created_during_the_search_appears_no_other_row_twice(taiga):
    rows = _rows(30)
    server = taiga(rows, max_page_size=10)
    server.before_request = (
        lambda number: number > 1 and rows.insert(0, Row(100 + number, created=START + timedelta(days=9))) or None
    )

    refs = _refs(_search())

    assert len(refs) == len(set(refs))
    assert set(range(1, 31)) <= set(refs)


def test_rows_created_within_one_millisecond_are_all_found(taiga):
    """Taiga cuts created_date to milliseconds in its answer but compares microseconds, so asking for
    rows up to the date it printed leaves out the very row that date came from."""
    taiga(_rows(40, step=timedelta(microseconds=100)), max_page_size=17)

    assert sorted(_refs(_search())) == list(range(1, 41))


def test_more_rows_than_a_page_with_one_creation_date(taiga):
    """An import can stamp thousands of tickets with the same moment."""
    taiga(_rows(5) + [Row(ref, created=START) for ref in range(100, 135)], max_page_size=10)

    assert len(set(_refs(_search()))) == 40


@pytest.mark.parametrize("entity_type", ["issue", "epic"])
def test_no_ticket_is_lost_on_a_list_that_changes_all_the_time(taiga, entity_type):
    """Random lists, from sparse to many tickets per moment, with a ticket gone or added before each
    request. What was there from start to end is found, or the answer says that it is incomplete.

    Pages of 5 and more: a row read by page number can move past the second look only when a whole
    page of tickets leaves within three requests, which takes a thousand of them at the real size."""
    complete = 0
    for seed in range(300):
        rng = random.Random(seed)
        spread = rng.choice([1, 20, 1_000, 100_000])  # microseconds from the first ticket to the last
        rows = [Row(ref, created=START + timedelta(microseconds=rng.randrange(spread))) for ref in range(1, 61)]
        rows.sort(key=lambda row: (row.created_date, row.ref), reverse=True)
        stay = {row.ref for row in rows}
        server = taiga(rows, max_page_size=rng.randint(5, 15))

        def change(number, rows=rows, rng=rng, stay=stay):
            if number > 500:
                pytest.fail("running in circles")
            if number > 1 and rows and rng.random() < 0.5:
                stay.discard(rows.pop(rng.randrange(len(rows))).ref)
            elif spread > 1_000 and entity_type != "epic":  # new tickets are the newest
                rows.insert(0, Row(1000 + number, created=START + timedelta(days=1, seconds=number)))

        server.before_request = change
        out = _search(entity_type=entity_type)

        if not out.get("incomplete"):
            complete += 1
            assert stay <= set(_refs(out)), f"seed {seed}"
            assert len(_refs(out)) == len(set(_refs(out)))
    assert complete > 200


@pytest.mark.parametrize("step", [timedelta(milliseconds=1), timedelta(microseconds=100)])
def test_full_pages_a_millisecond_apart_do_not_turn_the_walk_back(taiga, step):
    """The bound is rounded up, so on tickets this dense the next one could lie above the last and the
    same pages would be read until the deadline."""
    rows = [Row(100 * group + n, created=START + step * group) for group in range(5, 0, -1) for n in range(10)]
    server = taiga(rows, max_page_size=10)
    server.before_request = lambda number: pytest.fail("running in circles") if number > 40 else None

    assert len(set(_refs(_search()))) == 50


def test_the_walk_also_ends_where_taiga_prints_microseconds(taiga, monkeypatch):
    monkeypatch.setattr(fake_taiga_lists, "_as_json", lambda value: getattr(value, "isoformat", lambda: value)())
    server = taiga(_rows(60, step=timedelta(microseconds=20)), max_page_size=10)
    server.before_request = lambda number: pytest.fail("running in circles") if number > 40 else None

    assert sorted(_refs(_search())) == list(range(1, 61))


def test_rows_out_of_order_are_an_error_not_a_gap(taiga):
    """A server that ignores the sort would make the walk by date jump over rows."""
    rows = _rows(30)
    server = taiga(rows, max_page_size=10)
    get = server.get
    server.get = lambda endpoint, query=None, **kw: get(endpoint, {k: v for k, v in query.items() if k != "order_by"})
    rng = random.Random(1)
    rng.shuffle(rows)

    out = _search()

    assert out["incomplete"] is True
    assert "creation date" in out["error"]


# -- incomplete answers -----------------------------------------------------------------------------


def _assert_incomplete(out, code):
    """No ``matches`` and no ``count``: a script that files a ticket on ``count == 0`` must fail here."""
    assert out["code"] == code
    assert out["incomplete"] is True
    assert "incomplete" in out["error"].lower()
    assert not {"matches", "count", "truncated"} & set(out)


@pytest.mark.parametrize(
    "broken",
    [
        FakeResponse("<html>Bad gateway</html>", 502),
        FakeResponse([], 503, {"x-paginated": "true"}),  # python-taiga lets 501 to 599 pass as good
        FakeResponse({"_error_message": "gone"}, 404),
        FakeResponse({"_error_message": "odd"}, 200, {"x-paginated": "true"}),
        FakeResponse([], 200),  # no paging headers: nothing says whether more rows follow
        FakeResponse(
            [{"id": 1, "ref": 1, "status": 1, "created_date": "2026-01-01T00:00:00Z"}], 200, {"x-paginated": "true"}
        ),
        FakeResponse(["row"], 200, {"x-paginated": "true"}),
        FakeResponse({}, 200, {"x-paginated": "true"}),
        requests.ConnectionError("reset"),
    ],
    ids=[
        "502",
        "503-json",
        "404",
        "no-list",
        "no-paging-headers",
        "no-subject",
        "no-row",
        "empty-object",
        "connection",
    ],
)
def test_a_page_that_fails_in_the_middle_makes_the_answer_an_error(taiga, broken):
    server = taiga(_rows(40), max_page_size=10)

    def fail(number):
        if number >= 3:
            if isinstance(broken, Exception):
                raise broken
            return broken

    server.before_request = fail
    out = _search()

    _assert_incomplete(out, 502)
    assert out["rows_checked"] == 10
    assert out["partial_match_refs"] == list(range(40, 30, -1))


def test_one_failed_request_is_tried_again(taiga):
    server = taiga(_rows(40), max_page_size=10)
    server.before_request = lambda number: FakeResponse("oops", 503) if number == 3 else None

    assert sorted(_refs(_search())) == list(range(1, 41))


def test_a_refusal_keeps_taigas_code_and_is_not_repeated(taiga):
    server = taiga(_rows(3))
    server.before_request = lambda number: FakeResponse({"_error_message": "no permission"}, 403)

    out = _search()

    _assert_incomplete(out, 403)
    assert "no permission" in out["error"]
    assert len(server.queries) == 1


@pytest.fixture
def clock(monkeypatch):
    """Time that moves only when a test moves it, and a deadline 180 s after the start."""
    now = [1000.0]
    monkeypatch.setattr(taiga_tools, "TAIGA_SEARCH_DEADLINE", 180.0)
    monkeypatch.setattr(taiga_tools.time, "monotonic", lambda: now[0])
    return now


def test_the_deadline_ends_the_search_with_an_error(taiga, clock):
    server = taiga(_rows(100), max_page_size=10)

    def a_minute(number):
        clock[0] += 61

    server.before_request = a_minute
    out = _search(max_results=3, subject="~~~")

    _assert_incomplete(out, 504)
    assert out["partial_match_refs"] == []
    assert len(server.queries) == 3


def test_a_last_page_that_ends_after_the_deadline_still_counts(taiga, clock):
    server = taiga(_rows(5))
    server.before_request = lambda number: clock.__setitem__(0, clock[0] + 500)

    assert len(_refs(_search())) == 5


def test_reading_custom_attributes_counts_against_the_deadline(taiga, clock, monkeypatch):
    taiga(_rows(9))
    monkeypatch.setattr(taiga_tools, "fetch_entity", lambda *a: clock.__setitem__(0, clock[0] + 100) or object())
    monkeypatch.setattr(taiga_tools, "get_formatted_custom_attributes", lambda *a: [{"id": 1}])

    out = _search(include_custom_attributes=True)

    _assert_incomplete(out, 504)
    assert out["partial_match_refs"] == [9, 8]


def test_the_query_is_not_parsed_after_the_deadline(taiga, clock, monkeypatch):
    taiga(_rows(3))
    monkeypatch.setattr(taiga_tools, "list_all_tags", lambda slug: clock.__setitem__(0, clock[0] + 200) or [])

    _assert_incomplete(_search(query="open ones"), 504)  # _LLMMustNotRun would answer "Query parsing failed"


@pytest.mark.parametrize("key", ["id", "subject", "created_date", "tags"])
def test_a_row_that_cannot_be_compared_is_an_error(taiga, key):
    """Two rows with ``id: null`` would be one row seen twice, and a row without tags has no wanted tag."""
    server = taiga([Row(1)])
    row = server.get("issues").json()[0]
    row.update({key: None}) if key != "tags" else row.pop(key)
    server.before_request = lambda number: FakeResponse([row], 200, {"x-paginated": "true"})

    _assert_incomplete(_search(), 502)


def test_a_row_without_status_or_people_is_a_normal_row(taiga):
    taiga([Row(1, status=None, owner=None, assigned_to=None)])

    assert _refs(_search()) == [1]


@pytest.mark.parametrize("asked", [{"owner": "bob"}, {"assigned_to": "bob"}, {"status_names": ["ongoing"]}])
def test_no_lookup_starts_after_the_deadline(taiga, clock, monkeypatch, asked):
    """Each may ask the language model, and a client that has left does not need the answer."""
    taiga(_rows(3))
    _patch_llm(monkeypatch, asked)
    answer = taiga_tools.small_llm.invoke(None)
    monkeypatch.setattr(taiga_tools, "small_llm", SimpleNamespace(invoke=lambda _: late(answer)))

    def late(value):
        clock[0] += 200
        return value

    for name in ("find_users", "find_status_ids"):
        monkeypatch.setattr(taiga_tools, name, lambda *a, **kw: pytest.fail("asked although the time is up"))

    _assert_incomplete(_search(query="q"), 504)


def test_no_single_request_may_outlive_the_deadline(clock, monkeypatch):
    """python-taiga's requests wait up to 300 s for the next byte, longer than any client waits."""
    seen = []

    class _Requests:
        @staticmethod
        def get(url, **kwargs):
            seen.append(kwargs["timeout"])

    proxy = taiga_tools._TimeoutDefaultingRequests(_Requests, (10, 300))
    proxy.get("http://taiga.example.test")
    with taiga_tools._taiga_requests_end_by(1100.0):
        proxy.get("http://taiga.example.test")
        clock[0] = 1095.0
        proxy.get("http://taiga.example.test")
        clock[0] = 1200.0
        proxy.get("http://taiga.example.test")
    proxy.get("http://taiga.example.test")

    assert seen == [(10, 300), (10, 100.0), (5.0, 5.0), (1.0, 1.0), (10, 300)]


def test_the_search_bounds_its_own_requests(taiga, clock):
    server = taiga(_rows(12), max_page_size=10)
    server.before_request = lambda number: clock.__setitem__(0, clock[0] + 50)

    _search()

    assert server.timeouts == [(10, 180.0), (10, 130.0), (10, 80.0)]
    assert taiga_tools._http_deadline.get() is None


def test_attributes_cut_off_by_the_deadline_are_not_reported_as_empty(taiga, clock, monkeypatch):
    """The attribute reader answers ``[]`` for a failed request, and on the last match nothing after it
    would look at the clock."""
    taiga(_rows(1))
    monkeypatch.setattr(taiga_tools, "fetch_entity", lambda *a: object())
    monkeypatch.setattr(
        taiga_tools, "get_formatted_custom_attributes", lambda *a: clock.__setitem__(0, clock[0] + 200) or []
    )

    _assert_incomplete(_search(include_custom_attributes=True), 504)


def test_a_failing_sprint_list_is_an_error_answer(taiga, monkeypatch):
    def refused(slug):
        raise TaigaRestException("milestones", 403, "no permission", "GET")

    taiga([Row(1, milestone=4)])
    monkeypatch.setattr(taiga_tools, "list_milestones", refused)

    out = _search()

    assert (out["code"], "matches" in out) == (403, False)
    assert "no permission" in out["error"]


def test_an_incomplete_answer_says_so_whatever_was_asked_for(taiga):
    server = taiga(_rows(3))
    server.before_request = lambda number: FakeResponse("oops", 502)

    raw = search_entities_tool.invoke(
        {"project_slug": "p", "query": "all", "entity_type": "issue", "fields": ["matches.subject"], "compact": True}
    )

    assert "\n" not in raw
    _assert_incomplete(json.loads(raw), 502)


# -- max_results ------------------------------------------------------------------------------------


def test_the_cap_ends_the_listing(taiga):
    server = taiga(_rows(100), max_page_size=10)

    out = _search(max_results=4)

    assert (out["count"], out["truncated"]) == (4, True)
    assert len(server.queries) == 1


def test_the_cap_on_the_last_row_of_a_page_with_more_to_come_is_truncated(taiga):
    taiga(_rows(20), max_page_size=10)

    assert _search(max_results=10)["truncated"] is True


def test_the_cap_on_the_very_last_row_is_not_truncated(taiga):
    taiga(_rows(20), max_page_size=10)

    out = _search(max_results=20)

    assert (out["count"], out["truncated"]) == (20, False)


# -- filters asked of Taiga -------------------------------------------------------------------------


def test_status_ids_are_asked_of_taiga_in_one_parameter(taiga, monkeypatch):
    server = taiga([Row(1, status=7), Row(2, status=8), Row(3, status=9)])
    _patch_llm(monkeypatch, {"status_names": ["New", "Ready"]})
    monkeypatch.setattr(taiga_tools, "find_status_ids", lambda slug, kind, name: {"New": [7], "Ready": [9]}[name])

    assert _refs(_search(query="new or ready")) == [1, 3]
    assert server.asked == [{"project": 1, "status": "7,9"}]


def test_created_after_is_asked_as_the_utc_midnight_the_client_compares_with(taiga, monkeypatch):
    midnight = datetime(2026, 3, 1, tzinfo=timezone.utc)
    server = taiga([Row(1, created=midnight), Row(2, created=midnight - timedelta(milliseconds=1))])
    _patch_llm(monkeypatch, {"created_after": "2026-03-01"})

    assert _refs(_search(query="since march")) == [1]
    assert server.asked == [{"project": 1, "created_date__gte": "2026-03-01T00:00:00+00:00"}]


def test_tags_are_compared_here_not_by_taiga(taiga, monkeypatch):
    """Taiga matches ANY of several tags and minds their case; the search wants all, in any case."""
    server = taiga([Row(1, tags=[["UX", None], ["api", None]]), Row(2, tags=[["ux", None]]), Row(3)])
    _patch_llm(monkeypatch, {"tags": ["ux", "API"]})

    assert _refs(_search(query="tagged ux and api")) == [1]
    assert server.asked == [{"project": 1}]


@pytest.mark.parametrize(
    "params, name",
    [({"status_names": ["Open", "Bogus"]}, "Bogus"), ({"milestone": "Sprint 99"}, "Sprint 99")],
)
def test_an_unknown_status_or_sprint_is_named_in_the_answer(taiga, monkeypatch, params, name):
    """Without that, a misspelled name reads as "there is no such ticket"."""
    taiga([Row(1, status=7)])
    _patch_llm(monkeypatch, params)
    monkeypatch.setattr(taiga_tools, "find_status_ids", lambda slug, kind, wanted: [7] if wanted == "Open" else [])

    out = _search(query="q", fields=["matches.ref"])

    assert any(name in warning for warning in out["warnings"])


def test_a_sprint_is_also_checked_here(taiga, monkeypatch):
    """Epics have no sprint and Taiga is not asked for it, so all of them come back and none matches."""
    server = taiga([Row(1), Row(2)])
    _patch_llm(monkeypatch, {"milestone": "Sprint 4"})
    monkeypatch.setattr(taiga_tools, "find_milestone_id", lambda *a: 4)

    assert _refs(_search(query="epics in sprint 4", entity_type="epic")) == []
    assert server.asked == [{"project": 1}]


def test_filters_that_resolve_to_nothing_need_no_listing(taiga, monkeypatch):
    server = taiga(_rows(3))
    _patch_llm(monkeypatch, {"status_names": ["Bogus"]})
    monkeypatch.setattr(taiga_tools, "find_status_ids", lambda *a: [])

    out = _search(query="bogus ones")

    assert (out["matches"], out["truncated"]) == ([], False)
    assert server.queries == []


def test_a_person_who_left_is_still_searched_for(taiga, monkeypatch):
    server = taiga([Row(1), Row(2, owner=9, owner_extra_info={"id": 9, "username": "gone"})])
    _patch_llm(monkeypatch, {"owner": "gone"})
    monkeypatch.setattr(taiga_tools, "find_users", lambda slug, query=None: [])

    assert _refs(_search(query="filed by gone")) == [2]
    assert server.asked == [{"project": 1}]


def test_a_failed_model_call_is_not_an_unknown_status(taiga, monkeypatch):
    """The failure used to come back as "no such status" and was then cached for a day."""

    class _Status:
        id, name = 7, "In progress"

    server = taiga([Row(1, status=7)])
    project = taiga_tools.get_project("p")
    project.list_issue_statuses = lambda: [_Status]
    _patch_llm(monkeypatch, {"status_names": ["ongoing"]})
    parse = taiga_tools.small_llm
    calls = []

    class _ParsesThenFails:
        def invoke(self, messages):
            calls.append(messages)
            if len(calls) % 2:
                return parse.invoke(messages)
            raise TimeoutError("provider timed out")

    monkeypatch.setattr(taiga_tools, "small_llm", _ParsesThenFails())

    for _ in range(2):  # twice: the failure must not have been cached
        out = _search(query="ongoing ones")
        assert out["code"] == 500
        assert "Status lookup failed" in out["error"]
    assert len(calls) == 4
    assert server.queries == []


@pytest.mark.parametrize(
    "reply, refs",
    [
        ("[7]", [1]),
        ('["7"]', [1]),
        ("[7, 99]", None),
        ('{"id": 7}', None),
        ('["seven"]', None),
        ("sorry", None),
        ("[]", []),
    ],
)
def test_the_models_status_ids_are_checked(taiga, monkeypatch, reply, refs):
    """``["7"]`` was asked of Taiga as 7 and then compared as text with the 7 of each row, so every
    ticket Taiga returned was dropped again. An id the project does not have means a broken reply."""

    class _Status:
        id, name = 7, "In progress"

    class _Replies:
        answers = [json.dumps({"status_names": ["ongoing"]}), reply]

        def invoke(self, _messages):
            return AIMessage(content=self.answers.pop(0))

    taiga([Row(1, status=7), Row(2, status=8)])
    taiga_tools.get_project("p").list_issue_statuses = lambda: [_Status]
    taiga_tools.find_status_cache.clear()
    monkeypatch.setattr(taiga_tools, "small_llm", _Replies())

    out = _search(query="ongoing ones")

    if refs is None:
        assert "Status lookup failed" in out["error"]
        assert reply == "sorry" or "ids of this project" in out["error"]
    else:
        assert _refs(out) == refs


# -- tasks ------------------------------------------------------------------------------------------


def test_tasks_are_listed_directly_with_their_own_filters(taiga, monkeypatch):
    """Not story by story: that took one request per open story and never saw the tasks below."""
    server = taiga(
        [
            Row(1, "under an open story", owner=5, user_story=10),
            Row(2, "under a closed story", owner=5, user_story=11),
            Row(3, "without a story", owner=5, user_story=None),
            Row(4, "done", owner=5, server_is_closed=True, status_extra_info={"name": "Done", "is_closed": True}),
            Row(5, "somebody else's", owner=6),
        ]
    )
    _patch_llm(monkeypatch, {"owner": "5"})

    assert _refs(_search(query="tasks of 5", entity_type="task", open_only=True)) == [1, 2, 3]
    assert server.endpoints == ["tasks"]
    assert server.asked == [{"project": 1, "owner": 5, "status__is_closed": "false"}]


# -- sprint names -----------------------------------------------------------------------------------


def test_the_sprint_list_is_read_only_when_a_match_needs_it(taiga, monkeypatch):
    calls = []
    monkeypatch.setattr(
        taiga_tools, "list_milestones", lambda slug: calls.append(slug) or [{"id": 4, "name": "Sprint 4"}]
    )
    taiga(
        [
            Row(1, "none"),
            Row(2, "inline", milestone=4, milestone_name="Sprint 4"),
            Row(3, "id", milestone=4),
            Row(4, "id", milestone=4),
        ]
    )

    assert _search(subject="none")["matches"][0]["milestone_name"] is None
    assert _search(subject="inline")["matches"][0]["milestone_name"] == "Sprint 4"
    _search(subject="id", fields=["matches.ref"])
    assert calls == []

    assert [match["milestone_name"] for match in _search(subject="id")["matches"]] == ["Sprint 4", "Sprint 4"]
    assert calls == ["p"]
