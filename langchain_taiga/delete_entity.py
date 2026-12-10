"""Delete a Taiga entity through the MCP bridge, after the human confirms it (5.8.0).

MCP-only, like ``file_upload``: the confirmation is a dialog the client shows the
person, and a LangChain caller has no such channel. It is NOT ``ctx.elicit``: ``/mcp``
runs ``stateless_http``, and the MCP SDK builds a fresh transport per request in that
mode, so the answer to a pushed elicitation has nowhere to go (fastmcp refuses
``ctx.elicit`` on protocol 2026-07-28 outright). The tool uses the stateless
multi-round-trip pattern (SEP-2322) instead: the first call answers an
``InputRequiredResult`` carrying the dialog and a ``request_state`` bound to user,
entity and version; the client shows the dialog and repeats the call with the answer.
Every check runs again on that second call, and only ``action == "accept"`` deletes.

Spike 2026-12-10 (fastmcp 4.2.2, Claude Code 2.1.341): the dialog appears; Accept
arrives as ``accept`` with empty content, Decline as ``decline``; headless
``claude -p`` answers ``cancel`` by itself. A required boolean field could not be set
in Claude Code, hence the empty form.

The bridge trusts the client to ask a person; it cannot tell a person from client
code. A script with its own dialog handler (fastmcp, Agent SDK) can answer accept by
itself, and fastmcp takes a sealed answer again for 10 minutes. So only accounts whose
clients ask a person belong on the allowlist.
"""

from __future__ import annotations

import inspect
import json
import os
from typing import Any, Mapping, Optional, Union

import mcp_types
from fastmcp import Context
from fastmcp.tools import Tool
from taiga.exceptions import TaigaRestException

from langchain_taiga.tools import output, taiga_tools
from langchain_taiga.tools.taiga_tools import RefNumber

DELETE_USERS_ENV = "TAIGA_MCP_DELETE_USER_IDS"
CONFIRM_KEY = "confirm"
_EMPTY_FORM = {"type": "object", "properties": {}}
_LABELS = {"task": "task", "us": "user story", "issue": "issue", "epic": "epic"}


def allowed_user_ids() -> frozenset[int]:
    """The Taiga user ids that may delete, read on every call.

    Unset, blank or any entry that is not an integer means nobody: a typo in the chart
    must lock everyone out, not quietly drop one entry. Spaces and empty entries
    (``"5, 20,,"``) are fine.
    """
    raw = os.getenv(DELETE_USERS_ENV, "")
    entries = [part.strip() for part in raw.split(",") if part.strip()]
    if not all(entry.isdigit() for entry in entries):
        return frozenset()
    return frozenset(int(entry) for entry in entries)


# What blocks a delete, per type: (singular, plural, lister on the entity).
_CHILDREN = {
    "us": ("task", "tasks", "list_tasks"),
    "epic": ("user story", "user stories", "list_user_stories"),
}


def _snapshot(project_slug: str, norm_type: str, entity: Any) -> dict:
    """What is about to be deleted, so the transcript keeps the only copy left."""
    status = taiga_tools._status_summary(project_slug, norm_type, entity) or {}
    assignee = taiga_tools._assignee_summary(entity) or {}
    # Both helpers fall back to a lookup that answers "Unknown" / no username when it
    # fails; the only copy left must not lose them, an unassigned entity is fine.
    if getattr(entity, "status", None) is not None and status.get("name") in (
        None,
        "Unknown",
    ):
        raise ValueError("the status could not be resolved")
    if getattr(entity, "assigned_to", None) and not assignee.get("username"):
        raise ValueError("the assignee could not be resolved")
    history = taiga_tools.fetch_history(entity, norm_type) or []
    comments = [
        {
            "user": (entry.get("user") or {}).get("username"),
            "created_at": entry.get("created_at"),
            "comment": entry.get("comment"),
        }
        for entry in taiga_tools._filter_history(history, None, None, True, None)
    ]
    return {
        "subject": getattr(entity, "subject", None),
        "description": getattr(entity, "description", None),
        "status": status.get("name"),
        "assigned_to": assignee.get("username"),
        "tags": taiga_tools._normalize_tag_names(getattr(entity, "tags", None)),
        "watchers": list(getattr(entity, "watchers", None) or []),
        "comments": comments,
        "attachments": _attachment_names(entity),
    }


def _attachment_names(entity: Any) -> list:
    # python-taiga parses an error object (a 5xx it does not raise for) into
    # nameless entries: a missing name fails the snapshot instead of hiding a file.
    names = [getattr(a, "name", None) for a in entity.list_attachments() or []]
    if not all(isinstance(name, str) for name in names):
        raise ValueError("the attachment list came back without names")
    return names


def _delete_and_check(project: Any, norm_type: str, entity_ref: int, entity: Any):
    """Send the DELETE and find out whether it happened: ``(deleted, error)``.

    Only Taiga's own 204 counts as done. python-taiga raises only for 400-500, so a
    gateway 502-504 comes back as an ordinary response; requests follows a redirect
    to whatever 200 page it ends on; and a dropped connection becomes a 400 "Network
    error!" whether or not the request reached Taiga. Anything else is checked by
    reading the entity again: gone means deleted (True); still there means not
    deleted (False) only when Taiga itself refused with a 4xx, because a timed-out
    DELETE can still commit after the re-read; everything else is unknown (None).
    """
    try:
        response = entity.requester.delete(
            "/{endpoint}/{id}", endpoint=entity.endpoint, id=entity.id
        )
        status = getattr(response, "status_code", None)
        if status == 204:
            return True, None
        error: Exception = TaigaRestException(
            f"/{entity.endpoint}/{entity.id}",
            status,
            getattr(response, "text", ""),
            "DELETE",
        )
    except Exception as e:
        error = e
    try:
        still_there = taiga_tools.fetch_entity(project, norm_type, entity_ref)
    except Exception:
        return None, error
    if still_there is None:
        return True, error
    status = getattr(error, "status_code", None)
    refused = (
        isinstance(error, TaigaRestException)
        and str(error) != taiga_tools._TAIGA_NETWORK_ERROR
        and isinstance(status, int)
        and 400 <= status < 500
    )
    return (False if refused else None), error


def delete_entity(
    project_slug: str,
    entity_ref: int,
    entity_type: str,
    *,
    expected_version: Optional[int] = None,
    input_responses: Optional[Mapping[str, Any]] = None,
    request_state: Optional[str] = None,
    compact: bool = False,
) -> Union[str, mcp_types.InputRequiredResult]:
    """Ask for, or carry out, the deletion of one entity (flow: module docstring)."""
    norm_type = taiga_tools.normalize_entity_type(entity_type)
    if not norm_type:
        return output.error(
            f"Invalid entity type '{entity_type}'", 400, compact=compact
        )
    label = _LABELS[norm_type]
    target = {
        "project_slug": project_slug,
        "entity_ref": entity_ref,
        "entity_type": norm_type,
    }

    def refuse(message: str, code: int, **extra: Any) -> str:
        return output.error(
            message, code, compact=compact, target=target, deleted=False, **extra
        )

    try:
        user_id = taiga_tools._current_user_id()
    except Exception as e:
        return refuse(f"Could not tell who is calling: {e}", 502)
    if user_id not in allowed_user_ids():
        return refuse("This Taiga account may not delete through the MCP bridge.", 403)

    if input_responses is not None:
        # Decline, cancel or no answer: nothing will be deleted, so nothing is read.
        reply = input_responses.get(CONFIRM_KEY)
        action = getattr(reply, "action", None)
        if not isinstance(reply, mcp_types.ElicitResult) or action != "accept":
            return output.dumps(
                {"deleted": False, "action": action, "target": target},
                compact=compact,
                projected=True,
            )

    project = taiga_tools.get_project(project_slug)
    if not project:
        return refuse(f"Project '{project_slug}' not found", 404)
    try:
        entity = taiga_tools.fetch_entity(project, norm_type, entity_ref)
    except Exception as e:
        return refuse(f"Error fetching {label} {entity_ref}: {e}", 500)
    if not entity:
        return refuse(
            f"{label.capitalize()} #{entity_ref} not found in {project_slug}", 404
        )

    version = getattr(entity, "version", None)
    if expected_version is not None and version != expected_version:
        return refuse(
            f"{label.capitalize()} #{entity_ref} changed since it was read "
            f"(version {version}, expected {expected_version}); nothing was deleted.",
            409,
            current_version=version,
            expected_version=expected_version,
        )

    if norm_type in _CHILDREN:
        singular, plural, lister = _CHILDREN[norm_type]
        children = list(getattr(entity, lister)() or [])
        if children:
            refs = ", ".join(f"#{getattr(child, 'ref', '?')}" for child in children)
            word = singular if len(children) == 1 else plural
            return refuse(
                f"{label.capitalize()} #{entity_ref} still has {len(children)} {word} "
                f"({refs}); delete or move them first.",
                409,
            )

    bound = {
        "user": user_id,
        "project": project_slug,
        "type": norm_type,
        "ref": entity_ref,
    }
    if input_responses is None:
        subject = getattr(entity, "subject", "")
        return mcp_types.InputRequiredResult(
            input_requests={
                CONFIRM_KEY: mcp_types.ElicitRequest(
                    method="elicitation/create",
                    params=mcp_types.ElicitRequestFormParams(
                        mode="form",
                        message=(
                            f'Delete {label} #{entity_ref} "{subject}" '
                            f"in {project_slug}? This cannot be undone."
                        ),
                        requested_schema=_EMPTY_FORM,
                    ),
                )
            },
            request_state=json.dumps({**bound, "version": version}, sort_keys=True),
        )

    try:
        state = json.loads(request_state or "")
    except ValueError:
        state = None
    if not isinstance(state, dict):
        return refuse(
            "Confirmation arrived without its state; nothing was deleted.", 400
        )
    if any(state.get(key) != value for key, value in bound.items()):
        return refuse(
            "The confirmation was given for a different entity; nothing was deleted.",
            409,
        )
    if state.get("version") != version:
        return refuse(
            f"{label.capitalize()} #{entity_ref} changed while the confirmation was "
            f"open (version {version}, confirmed {state.get('version')}); "
            "nothing was deleted.",
            409,
        )

    try:
        snapshot = _snapshot(project_slug, norm_type, entity)
    except Exception as e:
        return refuse(
            f"Could not record the {label} before deleting it ({e}); "
            "nothing was deleted.",
            502,
        )

    deleted, error = _delete_and_check(project, norm_type, entity_ref, entity)
    if deleted is False:
        return refuse(
            f"Taiga did not delete {label} #{entity_ref}: {error}",
            taiga_tools._taiga_error_code(error, 502),
        )
    if deleted is None:
        return output.error(
            f"Could not tell whether {label} #{entity_ref} was deleted (Taiga "
            f"answered: {error}). Check it before retrying; the snapshot is its "
            "content in case it was.",
            502,
            compact=compact,
            target=target,
            deleted=None,
            snapshot=snapshot,
        )
    return output.dumps(
        {"deleted": True, "target": target, "snapshot": snapshot},
        compact=compact,
        projected=True,
    )


def delete_entity_by_ref_tool(
    project_slug: str,
    entity_ref: RefNumber,
    entity_type: str,
    ctx: Context,
    expected_version: Optional[int] = None,
    compact: bool = False,
):
    """Delete a Taiga task, issue, user story or epic by reference, once confirmed.

    Use when:
      - A ticket is obsolete, a duplicate or was created by mistake, and the person
        asked to delete it.

    Only the Taiga accounts listed in the bridge's TAIGA_MCP_DELETE_USER_IDS may delete;
    everyone else gets a 403. Before anything is deleted the person sees a dialog naming
    the entity and must press Accept. Decline, cancel, or a client that cannot show the
    dialog deletes nothing. A user story that still has tasks, or an
    epic that still has user stories, is refused: delete or move those first. Deleting
    cannot be undone; the answer carries a snapshot (subject, description, status,
    assignee, tags, watchers, comments, attachment names) as the only copy left.

    Args:
        project_slug: Project identifier.
        entity_ref: Visible reference number (not the database ID).
        entity_type: 'task', 'userstory', 'issue', or 'epic'.
        expected_version: The version the caller read and decided on. If the entity
            has changed since, nothing is asked or deleted and the answer is a 409
            carrying current_version.
        compact: Return single-line JSON without indentation.

    Returns:
        JSON with deleted (true or false) and target; on success also snapshot; on a
        refusal an error with its code.
    """
    return delete_entity(
        project_slug,
        entity_ref,
        entity_type,
        expected_version=expected_version,
        input_responses=ctx.input_responses,
        request_state=ctx.request_state,
        compact=compact,
    )


def mount(mcp_instance) -> None:
    """Register the delete tool on ``mcp_instance`` (``make_mcp`` calls this once)."""
    # Same registration rule as _register_mcp_tools: the whole docstring, and a worker
    # thread because every Taiga call blocks.
    mcp_instance.add_tool(
        Tool.from_function(
            delete_entity_by_ref_tool,
            description=inspect.getdoc(delete_entity_by_ref_tool),
            run_in_thread=True,
            annotations=mcp_types.ToolAnnotations(
                destructive_hint=True, read_only_hint=False, idempotent_hint=False
            ),
        )
    )
