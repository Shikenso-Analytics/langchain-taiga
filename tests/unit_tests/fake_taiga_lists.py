"""Taiga's list endpoints for the search tests: they filter, sort and page like the real ones.

The fake ENFORCES what it is sent instead of only recording it. A fake that ignored a parameter
could not tell a correct pushdown from one that drops a row the client-side filters would keep.
"""

import json
import re
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest import mock

import taiga.requestmaker
from taiga.requestmaker import RequestMaker

from langchain_taiga.tools.taiga_tools import _TimeoutDefaultingRequests

_CREATED = datetime(2026, 4, 1, 12, 0, tzinfo=timezone.utc)


def _as_aware(value):
    return datetime.fromisoformat(value) if isinstance(value, str) else value


def _as_json(value):
    """Datetimes the way Taiga's encoder writes them: cut to milliseconds, ``Z`` for UTC."""
    if not isinstance(value, datetime):
        return value
    text = value.isoformat()
    if value.microsecond:
        text = text[:23] + text[26:]
    return text.replace("+00:00", "Z")


class FakeResponse:
    def __init__(self, body, status_code=200, headers=None):
        self._body = body
        self.status_code = status_code
        self.headers = headers or {}
        self.text = body if isinstance(body, str) else json.dumps(body)

    def json(self):
        if isinstance(self._body, str):
            raise ValueError("not JSON")
        return self._body


class FakeTaigaLists(RequestMaker):
    """Stands in for ``project.requester``: python-taiga's own request code over a faked transport.

    So what python-taiga does to an answer (which statuses it raises for, what it makes of a failed
    connection) is what happens here too.

    ``rows`` are objects with the attributes of a Taiga row. ``server_is_closed`` is what the server
    knows about a row's status, kept apart from the ``status_extra_info`` the row carries, so a row
    can be open to the server while its closedness is unknowable to the client.
    ``before_request(number)`` runs ahead of each request (1, 2, ...): change ``rows`` in it, raise,
    or return a ``FakeResponse`` to answer instead of the list.
    """

    def __init__(self, rows, max_page_size=1000):
        super().__init__("/api/v1", "http://taiga.example.test", "token")
        self.rows = rows
        self.max_page_size = max_page_size
        self.before_request = lambda number: None
        self.endpoints = []
        self.queries = []
        self.timeouts = []

    @property
    def asked(self):
        """Each request's parameters, without the page size that every one carries."""
        return [{k: v for k, v in query.items() if k != "page_size"} for query in self.queries]

    def get(self, uri, query=None, **kwargs):
        transport = _TimeoutDefaultingRequests(SimpleNamespace(get=self._answer), (10, 300))
        with mock.patch.object(taiga.requestmaker, "requests", transport):
            return super().get(uri, query=query, **kwargs)

    def _answer(self, url, params, timeout, **_kwargs):
        endpoint, query = url.rsplit("/", 1)[1], dict(params)
        self.endpoints.append(endpoint)
        self.queries.append(query)
        self.timeouts.append(timeout)
        answer = self.before_request(len(self.queries))
        if answer is not None:
            return answer

        rows = [row for row in self.rows if self._matches(endpoint, row, query)]
        if query.get("order_by") == "-created_date" and endpoint != "epics":  # epics have no sort
            rows.sort(key=lambda row: (_as_aware(row.created_date), row.ref), reverse=True)

        size = min(int(query.get("page_size", 30)), self.max_page_size)
        page = int(query.get("page", 1))
        start = (page - 1) * size
        if page > 1 and start >= len(rows):
            return FakeResponse({"_error_message": "Page is not 'last'"}, 404)
        headers = {"x-paginated": "true", "x-paginated-by": str(size)}
        if start + size < len(rows):
            headers["X-Pagination-Next"] = "http://unreachable.example/next"
        return FakeResponse([self._row(row) for row in rows[start : start + size]], headers=headers)

    def _matches(self, endpoint, row, query):
        if "status__is_closed" in query:
            status = getattr(row, "status_extra_info", None) or {}
            if getattr(row, "server_is_closed", status.get("is_closed")) is True:
                return False
        if "is_closed" in query and endpoint == "userstories" and getattr(row, "is_closed", False) is True:
            return False
        for name in ("owner", "assigned_to", "milestone"):
            if (
                name in query
                and getattr(row, name, None) != query[name]
                and not (name, endpoint) == ("milestone", "epics")
            ):
                return False
        if "status" in query and str(row.status) not in str(query["status"]).split(","):
            return False
        created = _as_aware(row.created_date)
        if "created_date__gte" in query and created < _as_aware(query["created_date__gte"]):
            return False
        if "created_date__lte" in query and created > _as_aware(query["created_date__lte"]):
            return False
        if "q" in query:
            text = f"{row.subject} {row.ref} {getattr(row, 'description', '')}".lower().split()
            return all(word.lower() in text for word in re.findall(r'"([^"]+)"', query["q"]))
        return True

    @staticmethod
    def _row(row):
        fields = {name: _as_json(value) for name, value in vars(row).items()}
        fields.pop("server_is_closed", None)
        fields.pop("description", None)  # no list row of Taiga's carries one
        fields.setdefault("id", row.ref)
        return fields


class Row:
    """One Taiga row; any attribute can be given."""

    def __init__(self, ref, subject="Test", created=None, **attributes):
        self.ref = ref
        self.subject = subject
        self.status = 100
        self.status_extra_info = {"name": "New", "is_closed": False}
        self.owner = self.assigned_to = self.milestone = None
        self.tags = []
        self.created_date = created or _CREATED
        self.__dict__.update(attributes)
