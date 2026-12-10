"""delete_entity (5.8.0): who may delete, what is refused, and only Accept deletes."""

import json
from types import SimpleNamespace

import mcp_types as mt
import pytest
from taiga.exceptions import TaigaRestException

from langchain_taiga import delete_entity as de
from langchain_taiga.tools import taiga_tools


class _Entity(SimpleNamespace):
    def __init__(self, **kw):
        defaults = dict(
            id=500,
            ref=5,
            version=7,
            subject="Old task",
            description="d",
            tags=[["x", None]],
            watchers=[20],
            children=[],
            attachments=[SimpleNamespace(name="a.png")],
            endpoint="tasks",
            status=11,
            assigned_to=20,
            delete_error=None,
            delete_status=204,
        )
        defaults.update(kw)
        super().__init__(**defaults)
        self.deleted_calls = []
        self.requester = SimpleNamespace(delete=self._requester_delete)

    def list_tasks(self):
        return self.children

    def list_user_stories(self):
        return self.children

    def list_attachments(self):
        return self.attachments

    def _requester_delete(self, uri, query=None, **params):
        """python-taiga's RequestMaker.delete: raises only for 400-500, returns 5xx."""
        self.deleted_calls.append(uri.format(**params))
        if self.delete_error:
            raise self.delete_error
        return SimpleNamespace(status_code=self.delete_status, text="")


HISTORY = [
    {
        "comment": "please check",
        "created_at": "2026-12-01T10:00:00Z",
        "user": {"pk": 5, "username": "alice"},
    },
    {
        "comment": "",
        "created_at": "2026-12-02T10:00:00Z",
        "user": {"pk": 20, "username": "bob"},
    },
]


@pytest.fixture
def env(monkeypatch):
    state = SimpleNamespace(
        entity=_Entity(),
        uid=20,
        history=lambda entity, norm: HISTORY,
        # what a read after a delete attempt finds: the entity, None or a raise
        reread=lambda: state.entity,
    )
    monkeypatch.setenv(de.DELETE_USERS_ENV, "20")
    monkeypatch.setattr(
        taiga_tools,
        "get_project",
        lambda slug: SimpleNamespace(slug=slug) if slug in ("p", "q") else None,
    )
    monkeypatch.setattr(
        taiga_tools,
        "fetch_entity",
        lambda project, norm, ref: (
            state.reread() if state.entity.deleted_calls else state.entity
        ),
    )
    monkeypatch.setattr(taiga_tools, "_current_user_id", lambda: state.uid)
    monkeypatch.setattr(
        taiga_tools, "fetch_history", lambda entity, norm: state.history(entity, norm)
    )
    monkeypatch.setattr(
        taiga_tools,
        "_status_summary",
        lambda slug, norm, entity: {"name": "New", "is_closed": False},
    )
    monkeypatch.setattr(
        taiga_tools,
        "_assignee_summary",
        lambda entity: {"id": 20, "username": "bob", "full_name": "A"},
    )
    return state


def _state(**over):
    base = {"user": 20, "project": "p", "type": "task", "ref": 5, "version": 7}
    base.update(over)
    return json.dumps(base, sort_keys=True)


def _answer(action, content=None):
    return {de.CONFIRM_KEY: mt.ElicitResult(action=action, content=content)}


def _call(entity_type="task", ref=5, project="p", **kw):
    result = de.delete_entity(project, ref, entity_type, **kw)
    return result if isinstance(result, mt.InputRequiredResult) else json.loads(result)


def _accept(**kw):
    return _call(
        input_responses=_answer("accept", {}),
        request_state=kw.pop("request_state", _state()),
        **kw,
    )


def test_first_call_asks_and_deletes_nothing(env):
    result = _call()
    assert isinstance(result, mt.InputRequiredResult)
    request = result.input_requests[de.CONFIRM_KEY]
    assert (
        request.params.message
        == 'Delete task #5 "Old task" in p? This cannot be undone.'
    )
    assert request.params.requested_schema == {"type": "object", "properties": {}}
    assert json.loads(result.request_state) == {
        "user": 20,
        "project": "p",
        "type": "task",
        "ref": 5,
        "version": 7,
    }
    assert env.entity.deleted_calls == []


def test_accept_deletes_and_returns_the_snapshot(env):
    out = _accept()
    assert out["deleted"] is True
    assert env.entity.deleted_calls == ["/tasks/500"]
    assert out["target"] == {
        "project_slug": "p",
        "entity_ref": 5,
        "entity_type": "task",
    }
    snap = out["snapshot"]
    assert snap["subject"] == "Old task" and snap["description"] == "d"
    assert snap["tags"] == ["x"] and snap["watchers"] == [20]
    assert snap["status"] == "New" and snap["assigned_to"] == "bob"
    assert snap["comments"] == [
        {
            "user": "alice",
            "created_at": "2026-12-01T10:00:00Z",
            "comment": "please check",
        }
    ]
    assert snap["attachments"] == ["a.png"]


@pytest.mark.parametrize(
    "responses, action",
    [(_answer("decline"), "decline"), (_answer("cancel"), "cancel"), ({}, None)],
)
def test_decline_cancel_or_no_answer_deletes_nothing(env, responses, action):
    out = _call(input_responses=responses, request_state=_state())
    assert out["deleted"] is False and out["action"] == action
    assert env.entity.deleted_calls == []


def test_a_user_off_the_allowlist_is_refused(env):
    env.uid = 6
    out = _call()
    assert out["code"] == 403
    assert env.entity.deleted_calls == []
    env.uid = 20  # control: the same call by an allowed user asks
    assert isinstance(_call(), mt.InputRequiredResult)


@pytest.mark.parametrize("value", [None, "", "  ", "5,x", "20,x"])
def test_no_valid_allowlist_lets_nobody_delete(env, monkeypatch, value):
    if value is None:
        monkeypatch.delenv(de.DELETE_USERS_ENV, raising=False)
    else:
        monkeypatch.setenv(de.DELETE_USERS_ENV, value)
    assert _call()["code"] == 403
    assert _accept()["code"] == 403
    assert env.entity.deleted_calls == []


def test_the_allowlist_tolerates_spaces_and_empty_entries(env, monkeypatch):
    monkeypatch.setenv(de.DELETE_USERS_ENV, "5, 20,,")
    assert de.allowed_user_ids() == frozenset({5, 20})
    assert isinstance(_call(), mt.InputRequiredResult)


def test_a_stale_expected_version_is_refused_without_asking(env):
    out = _call(expected_version=6)
    assert out["code"] == 409
    assert out["current_version"] == 7 and out["expected_version"] == 6
    assert env.entity.deleted_calls == []


@pytest.mark.parametrize(
    "entity_type, child_word", [("userstory", "task"), ("epic", "user stor")]
)
def test_a_story_with_tasks_and_an_epic_with_stories_are_refused(
    env, entity_type, child_word
):
    env.entity.children = [SimpleNamespace(ref=11), SimpleNamespace(ref=12)]
    out = _call(entity_type=entity_type)
    assert out["code"] == 409
    assert (
        "#11" in out["error"] and "#12" in out["error"] and child_word in out["error"]
    )
    out = _accept(
        entity_type=entity_type,
        request_state=_state(type="us" if entity_type == "userstory" else "epic"),
    )
    assert out["code"] == 409
    assert env.entity.deleted_calls == []
    env.entity.children = []  # control: without children the same call asks
    assert isinstance(_call(entity_type=entity_type), mt.InputRequiredResult)


def test_a_change_while_the_dialog_was_open_deletes_nothing(env):
    out = _accept(request_state=_state(version=6))
    assert out["code"] == 409
    assert "changed while the confirmation was open" in out["error"]
    assert env.entity.deleted_calls == []


@pytest.mark.parametrize(
    "over", [{"ref": 6}, {"type": "issue"}, {"project": "q"}, {"user": 5}]
)
def test_a_confirmation_for_another_entity_is_refused(env, over):
    out = _accept(request_state=_state(**over))
    assert out["code"] == 409
    assert env.entity.deleted_calls == []


@pytest.mark.parametrize("state", [None, "not json", "[1, 2]"])
def test_a_garbled_state_deletes_nothing(env, state):
    out = _call(input_responses=_answer("accept", {}), request_state=state)
    assert out["code"] == 400
    assert env.entity.deleted_calls == []


def test_an_entity_gone_before_the_second_leg_is_404(env, monkeypatch):
    monkeypatch.setattr(taiga_tools, "fetch_entity", lambda project, norm, ref: None)
    assert _accept()["code"] == 404


def test_taiga_refusing_the_delete_keeps_its_code(env):
    env.entity.delete_error = TaigaRestException(
        "u", 403, '{"_error_message": "No permission"}', "DELETE"
    )
    out = _accept()
    assert out["code"] == 403
    assert out["deleted"] is False
    assert "snapshot" not in out


@pytest.mark.parametrize("status", [503, 200])
def test_an_unclear_answer_with_the_entity_still_there_keeps_the_snapshot(env, status):
    """python-taiga raises nothing for 502-504, and requests follows a redirect to a
    200 page: neither is Taiga's 204, and the delete may still land, so the answer is
    'unknown' with the snapshot, never success and never a dropped copy."""
    env.entity.delete_status = status
    out = _accept()
    assert out["deleted"] is None
    assert out["code"] == 502
    assert out["snapshot"]["subject"] == "Old task"


def test_a_timeout_with_the_entity_still_visible_keeps_the_snapshot(env):
    """The re-read can run before a timed-out DELETE commits."""
    env.entity.delete_error = TaigaRestException("u", 400, "Network error!", "DELETE")
    out = _accept()
    assert out["deleted"] is None
    assert out["snapshot"]["subject"] == "Old task"


def test_attachments_without_a_name_fail_the_snapshot(env):
    """python-taiga parses an error object as a list of nameless attachments."""
    env.entity.attachments = [object()]
    out = _accept()
    assert out["code"] == 502
    assert env.entity.deleted_calls == []


def test_a_gateway_error_after_the_delete_went_through_reports_deleted(env):
    env.entity.delete_status = 503
    env.reread = lambda: None
    out = _accept()
    assert out["deleted"] is True
    assert out["snapshot"]["subject"] == "Old task"


def test_an_unclear_outcome_keeps_the_snapshot(env):
    """A dropped connection (python-taiga's 400 "Network error!") and a failed re-read:
    the delete may have happened, so the only copy must come back."""

    def unreadable():
        raise RuntimeError("taiga down")

    env.entity.delete_error = TaigaRestException("u", 400, "Network error!", "DELETE")
    env.reread = unreadable
    out = _accept()
    assert out["deleted"] is None
    assert out["code"] == 502
    assert out["snapshot"]["subject"] == "Old task"


def test_a_failed_snapshot_deletes_nothing(env):
    def boom(entity, norm):
        raise RuntimeError("history down")

    env.history = boom
    out = _accept()
    assert out["code"] == 502
    assert env.entity.deleted_calls == []


def test_an_unknown_type_or_project_is_refused(env):
    assert _call(entity_type="wiki")["code"] == 400
    assert _call(project="nope")["code"] == 404


@pytest.mark.parametrize(
    "summary, value",
    [
        ("_status_summary", {"name": "Unknown", "is_closed": None}),
        ("_assignee_summary", {"id": 20, "username": None}),
    ],
)
def test_an_unresolved_status_or_assignee_fails_the_snapshot(
    env, monkeypatch, summary, value
):
    """The fallback lookups answer "Unknown" / no username when they fail: the only
    copy left must not lose the status or the assignee."""
    monkeypatch.setattr(taiga_tools, summary, lambda *args: value)
    out = _accept()
    assert out["code"] == 502
    assert env.entity.deleted_calls == []


def test_an_unassigned_entity_still_deletes(env, monkeypatch):
    env.entity.assigned_to = None
    monkeypatch.setattr(taiga_tools, "_assignee_summary", lambda entity: None)
    out = _accept()
    assert out["deleted"] is True and out["snapshot"]["assigned_to"] is None
