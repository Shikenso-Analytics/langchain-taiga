# langchain-taiga

[![PyPI version](https://badge.fury.io/py/langchain-taiga.svg)](https://pypi.org/project/langchain-taiga/)

[Taiga](https://docs.taiga.io/) integration for [LangChain](https://github.com/langchain-ai/langchain) and the [Model Context Protocol](https://modelcontextprotocol.io/).

The package ships three things in one install:

1. **27 LangChain tools** for Taiga (entities, wiki, custom attributes, members, sprint planning).
2. **A `TaigaToolkit`** that bundles them for one-line LangChain agent setup.
3. **An MCP server in two flavours:**
   - **Stdio mode** — single-user, local credentials in env vars. For Claude Desktop, Claude Code, VSCode local.
   - **Remote mode** — multi-tenant HTTP server with OAuth 2.1 + PKCE + Dynamic Client Registration. For [claude.ai Custom Connectors](https://support.anthropic.com/en/articles/11175166-getting-started-with-custom-connectors-using-remote-mcp), [VSCode Web](https://vscode.dev/), Claude Desktop with HTTP transport, etc. Each user signs in with their own Taiga credentials; the server stores no static API key.

The 27 tools:

- **`create_entity_tool`**: Creates user stories, tasks, issues and epics in Taiga. `status` is resolved for **every** entity type and an unknown one is a 404 — before 2.18.0 only issues did that: user stories dropped the status silently and landed in the project default, tasks raised `IndexError` behind a "Creation failed: list index out of range", and epics ignored it. Pass `milestone` to file it straight into a sprint (the sprint name, or `current`). Since 2.23.0 `custom_attributes` (names or ids) are checked before the entity is created and set right after; if only that write fails the answer still says `created` and adds `custom_attributes_error`.
- **`search_entities_tool`**: Searches for user stories, tasks, issues and epics in Taiga. Returns `{matches, count, max_results, truncated}`. Supports `max_results` and `include_custom_attributes` (default `False` — opt-in to avoid an N+1 fetch storm). Date filters are tz-aware. Each match reports both `owner` (who filed it) and `assigned_to` (who is responsible now), and either can be filtered on — "issues created by jdoe" vs. "issues assigned to jdoe" — plus `is_closed`, `milestone` and `milestone_name`, so grouping by sprint or dropping finished work needs no per-match detail call. Pass `open_only=True` to exclude closed items: negation is *not* expressible in the query text, and phrasing it there ("not closed and not archived") only strikes the status names that literally appear, leaving siblings like "Done" or "Rejected" in the filter. Pass `subject` instead of `query` to find the item whose subject is a known exact string (a ticket a script filed under a job name, say): it is compared character for character after trimming whitespace and never goes through the language model, which can turn a bare identifier into a filter that matches nothing. `fields` and `compact` cut the answer down (see [Token-lean reads](#token-lean-reads)); `count`, `max_results`, `truncated` and `warnings` always stay.
- **Searching a large project** (5.9.0): the search reads pages of 1,000 rows instead of 30, asks Taiga for the statuses and the creation date too, and narrows an exact `subject` with Taiga's own search first. Measured on a project with 92,000 issues: an exact `subject` takes 0.05 s (before: 51 minutes, so every client gave up), its 2,600 open issues 1.5 s. What changed in the answers:
  - **Tasks** come from Taiga's task list instead of open story by open story, so tasks under a closed story and tasks without a story are found too.
  - **A search that could not check every row is an error**: `error`, `code`, `incomplete: true`, `rows_checked` and `partial_match_refs`, without `matches` and `count`, so a script that creates a ticket when it finds none cannot take it for "no match". That happens when Taiga fails in between (each page is tried twice) or after `TAIGA_SEARCH_DEADLINE` seconds.
  - **`warnings`** names a status or sprint in the query that the project does not have. The answer is empty then, as before, but says why.
  - **`truncated`** is true when `max_results` ended the search while rows were still unchecked, and no longer when the last match was the last row.
  - **Text in a query** is matched against subjects only. It always was: Taiga's lists carry no descriptions.
  - On projects with more than 1,000 rows of a type, the rows after the first 1,000 come newest first.
- **`get_kanban_board_tool`**: Returns the user-story Kanban board grouped into ordered status columns (mirrors the Taiga UI). Each column carries `status`, `status_id`, `order`, `is_closed`, `wip_limit` and `cards` (sorted by `kanban_order`); `include_closed=False` hides closed columns and, since 2.19.0, asks Taiga for open stories only instead of listing the whole project first. `statuses` (exact names or ids) limits the board to those columns and is pushed down the same way. With `fields`, cards can also carry `modified_date`, `created_date`, `due_date`, `tags` and `is_blocked`, and since 2.20.0 `tasks`: a summary of every task of the story (`id`, `ref`, `subject`, `status_id`, `is_closed`, `is_blocked`, `is_iocaine`), fetched in the same request via Taiga's `include_tasks=1`. Three more card keys cost one request per card and come only when a path names them: `custom_attributes` (values by attribute id), and `last_activity_at` / `last_comment_at` for the users in `activity_users` (usernames, ids or `me`). The server reads them in parallel, and a card that still fails after one retry fails the whole call rather than coming back empty. Since 2.23.0 `tasks.custom_attributes` (one request per task, named-only, read the same way) and, whenever a `custom_attributes` path is asked for, `custom_attribute_names` (attribute names by id per kind). User stories only.
- **A user story's `is_closed` is the one Taiga's web client shows** (5.7.0): the story's own flag, which Taiga sets once every task is closed without changing the status, in `search_entities_tool` (`is_closed`, `open_only`), `get_entity_by_ref_tool` (a top-level `is_closed` for every type) and `update_entity_by_ref_tool(read_back=True)`. Before, they read the status's flag, so a story whose tasks were all closed still came back open.
- **Tags and sprints on the board** (5.6.0): `tags` keeps the stories carrying at least one of the given tags and is asked of Taiga like `statuses` (`tags=<a>,<b>`; Taiga matches ANY of them), so a routine that goes through the stories marked for one person reads those stories only (on a board whose one column holds ~900 stories, ~400 KB, to find 16). Cards can carry `id`, `milestone` and `milestone_name` (from the row) and `sprint_finish`, the sprint's estimated finish date, which costs one cached read per board and therefore comes only when a path names it.
- **Several boards in one call** (2.23.0): `get_kanban_board_tool` with `project_slugs` or `slug_prefix` instead of `project_slug` (until 5.0.0 a separate `get_kanban_boards_tool`), the same `fields` / `statuses` / `include_closed` / `activity_users` for every board, read one after another, at most 20. A board that fails is an entry with `error` and `code` and is listed in `failed`, so it never reads as an empty board.
- **`get_entity_by_ref_tool`**: Gets a user story, task or issue by reference. The response includes `owner` (`{id, username, full_name}` — the creator, which Taiga tracks separately from `assigned_to` and which no longer needs a history walk to recover). For user stories, the response also includes a `points` field (`{role_name: value}` shape, symmetric to `set_userstory_points_tool`'s input) so a read + write round-trip stays in the same vocabulary. `tags` is returned as flat names (not Taiga's `[name, color]` wire shape) for the same reason — it is exactly what `update_entity_by_ref_tool(tags=…)` takes as input. Pass `include_history=False` when only the current state is needed: history is 84–97% of this payload on real tickets (up to ~190 KB for one busy story, which drops to ~4 KB), and skipping it also saves an API round-trip. The `history` key is then omitted rather than empty, because an empty history is a real answer — Taiga writes no entry for creation, so a never-edited ticket genuinely has none. Since 2.19.0, `fields` fetches only what the listed paths need (history, tasks, custom attributes and user lookups are skipped otherwise), and `history_since` / `history_user` (`me`, a username or an id) / `history_comments_only` / `history_limit` filter the history rows, with `history_total` and `history_returned` saying how much was left out. Since 2.22.0 `related.tasks.history` embeds each task's history, filtered like the story's; it needs `history_since` and reads only the tasks modified since then (one call for a 306-task story: 63 KB, 3.9 s). Since 2.20.0 a `fields` path can also ask for `status_id`, a user story's `assigned_users` (`{id, username, full_name}` each) and `related.tasks.id` / `status_id` / `modified_date`; none of them appear in the default answer.
- **`update_entities_by_ref_tool`** (2.22.0): Applies one change (status, assignee, watchers, tags, comment) to up to 100 entities of one type in a single call — each gets exactly what `update_entity_by_ref_tool(strict=True)` would do for it: its own PATCH, its own `expected_version` and its own answer (with `target`, and `state` when `read_back` is on, the default). An item can bring its own comment. One entity failing does not stop the others; `succeeded` and `failed` list the refs. Built for hand-overs of many tasks at once. Since 5.4.0 it also takes `user_story_ref`, to move every listed task to one user story.
- **`update_entity_by_ref_tool`**: Updates a user story, task or issue by reference. Since 2.18.0 this includes `milestone` — the sprint name, or `current` for the sprint covering today, or an empty string to take it out of its sprint. Sprint membership previously had no MCP path at all and needed a hand-rolled REST `PATCH`. User stories and issues only: a task's sprint follows its user story, and epics have none. Since 2.19.0 it also takes `comment`, `watchers` (+ `watchers_mode`) and `tags` (+ `tags_mode`) and sends everything in **one** PATCH, so a hand-over leaves one history entry. `strict=True` resolves status and assignee only exactly (never through the language model, which otherwise matches "finished" to "Done"), and `read_back=True` returns what Taiga stored (`state`, the newest `history_entry`, and `comment_entries`). Since 2.20.0 `assigned_users` sets a user story's complete assignee list in the same PATCH, always resolved exactly, and `read_back` reports it; `state.ids` carries the stored status, assignee, watchers and assignees as ids, which is what a scripted write compares against. Since 2.21.0 `expected_version` ties a write to the version the caller read (`get_entity_by_ref_tool` returns it as `version` on request): if the entity has changed since, nothing is written and the answer is a 409 with `current_version`. A new-style answer also names its `target` (project, ref, type). Since 5.4.0 `user_story_ref` moves a task to another user story (e.g. the open tasks of a story split at the end of a sprint); the task takes that story's sprint along, which Taiga requires, and `read_back` reports `user_story_ref` plus `ids.user_story` / `ids.milestone`.
- **Comments, watchers and tags** go through `update_entity_by_ref_tool` (`comment`, `watchers` + `watchers_mode`, `tags` + `tags_mode`), in the same PATCH as any other field, so a hand-over is one history entry. Since 5.3.0 `edit_comment_id` (the id of the comment's history entry, as `get_entity_by_ref_tool` returns it) makes `comment` replace that comment instead of adding one: Taiga keeps the entry's id and date, stores the old text under `comment_versions` and writes no new history entry. Only the comment's author or a project admin may edit it. `add_comment_by_ref_tool`, `manage_watchers_by_ref_tool` and `manage_tags_by_ref_tool` were removed in 5.0.0; their behaviour is unchanged, only an unchanged list now writes nothing instead of answering "No … change".
  - **Watchers:** Adds, replaces, or removes watchers on a user story, task, issue or epic by reference. Watcher identifiers (usernames, full names, or numeric user ids) are resolved exactly and case-insensitively against the project's members — no fuzzy matching. `watchers_mode="add"` merges into the existing watchers, `watchers_mode="replace"` sets them to exactly the given users (empty list clears all), `watchers_mode="remove"` drops the given users.
  - **Tags:** Adds, replaces, or removes tags on a user story, task, issue or epic by reference. `tags_mode="add"` (the default) merges into the existing tags, `tags_mode="replace"` sets them to exactly the given list (empty list clears all), `tags_mode="remove"` drops the given tags. Matching is case-insensitive and the spelling already stored in Taiga wins, so adding `Voice` to an entity tagged `voice` is a no-op rather than a duplicate or a rename. Tags unknown to the project are created implicitly by Taiga and reported back in `created_tags`, so a typo is visible instead of silently becoming a permanent project tag; the project tag list is read *before* the write, because Taiga registers a new tag as part of that same save. `created_tags: null` means the list could not be read and nothing was verified — distinct from `[]`, which means nothing new was created.
- **`delete_entity_by_ref_tool`** (5.8.0, MCP only): Deletes a task, issue, user story or epic by reference. Only the Taiga user ids listed in `TAIGA_MCP_DELETE_USER_IDS` (comma-separated; unset, blank or a non-number in it means nobody) may delete. Before anything is deleted the client shows the person a dialog naming the entity; only Accept deletes, and Decline, cancel or a client that cannot show the dialog delete nothing (headless Claude Code answers `cancel`). The bridge trusts the client to ask a person: a script with its own dialog handler can answer accept by itself, so list only accounts whose clients ask a person. A user story with tasks and an epic with user stories are refused until those are moved or deleted, `expected_version` ties the call to the version the caller read, and the answer carries a `snapshot` (subject, description, status, assignee, tags, watchers, comments, attachment names) as the only copy left. The confirmation uses the stateless multi-round-trip protocol (SEP-2322), so it works with the bridge's `stateless_http`.
- **`create_attachment_upload_by_ref_tool`**: Attaches a file from one of three sources, exactly one per call. With `url=` the server downloads an http(s) URL (same 25 MB cap, attachment named after the URL's file name; replaces `add_attachment_by_ref_tool`, removed in 5.0.0). With `filename=` it returns a single-use URL for uploading a **local** file, so the bytes never pass through the model's context. The tool costs the same few hundred tokens whether the file is 2 KB or 20 MB — inlining a 500 KB screenshot as base64 in a tool call costs roughly 200k. Validates the target entity before minting the ticket, then `POST` the raw file bytes to the returned `upload_url` (a ready-to-run `curl` command comes back with it). The URL expires after `TAIGA_MCP_UPLOAD_TICKET_TTL` seconds (default 600), is bound at issue time to one user, entity and filename, and is refused on second use. Bodies over `TAIGA_MCP_MAX_UPLOAD_BYTES` (default 25 MB) are rejected mid-stream, and at most `TAIGA_MCP_UPLOAD_CONCURRENCY` (default 4) uploads reach Taiga at once — python-taiga's multipart POST reads the file back into memory to build the request, so both limits together are what keeps the pod inside its memory budget. Needs a shell on the calling client. On claude.ai (no shell) pass `uploaded_file=<name>` instead: the user drops the file into the chat's file upload (`file_manager`, an MCP App; needs `langchain-taiga[apps]` on the server), and the server attaches it from there. In-chat uploads are capped at 2.5 MB per upload (the drop zone sends it base64 in one MCP request, and the MCP SDK refuses request bodies over 4 MiB; bigger files take the curl path), 10 uploads per user and 50 MB across all users, kept for 15 minutes and scoped to the Taiga user; `read_file` shows only a short preview, so a file never enters the model's context. A client that can neither reach the upload URL nor offer a chat upload (an unattended agent in a sandbox that blocks this server) passes the text itself: `filename=<name>` with `content=<text>` attaches a small text file (a report, a CSV) right away. The text then passes through the model's context, and the whole call must stay under the MCP SDK's 4 MiB request limit.
- **`list_attachments_by_ref_tool`**: List all attachments on an entity with fresh signed download URLs. URL tokens from the Taiga UI/webhook diff expire after ~6 min; this tool re-mints them on every call.
- **`get_attachment_by_ref_tool`**: Fetch a specific attachment by ID and return its content base64-encoded inline. Refuses files larger than `TAIGA_MAX_INLINE_ATTACHMENT_BYTES` (default 10 MB) — for larger files use `list_attachments_by_ref_tool` and `curl` the `download_url` out-of-band. When the server runs in the same cluster as Taiga, set `TAIGA_MEDIA_URL` to Taiga's internal gateway (e.g. `http://taiga-gateway.taiga.svc.cluster.local`): attachment URLs are signed for the public host, and a pod usually cannot reach its own cluster's load balancer.
- **`promote_issue_to_userstory_tool`**: Promotes an issue to a user story, preserving comments and history.
- **`list_custom_attributes_tool`**: Lists custom-attribute definitions for a project + entity type, including dropdown `choices` (parsed) and the raw `extra` field — so an agent can discover the valid options for a dropdown attribute before writing via `update_entity_by_ref_tool(custom_attributes=…)`. Since 2.23.0 `choices` is also filled when Taiga stores the options as a list (attributes created through the API) — before, those dropdowns listed no choices.
- **Custom-attribute values** are written through `update_entity_by_ref_tool(custom_attributes=…)` (`set_custom_attributes_tool` was folded in, 5.0.0). Values are keyed by attribute name (any case) or id. Since 2.23.0 every value is checked first — an unknown attribute or a dropdown value outside its choices is a 400 that lists what is valid, and nothing is written — and all values go out in one PATCH.
- **`get_custom_attributes_tool`**: Reads custom-attribute values from a user story, task or issue as the raw `attributes_values` map (by attribute id) plus its `version`. Takes `fields` and `compact`. `get_entity_by_ref_tool` carries the same values by name.
- **`sort_kanban_by_rice_tool`**: Re-orders Kanban swimlanes using a RICE-style score. Closed status columns (Done, Cancelled, …) are skipped — re-ranking already-completed work has no value. Each entry in `columns_updated` carries `status_name` alongside `status_id` so consumers don't need to round-trip through Taiga to translate the id.
- **`set_userstory_points_tool`**: Sets Taiga story points on a user story for one or more roles (Developer, UX, Design, …). Resolves role names + point values to internal IDs at runtime so it adapts to per-project scales. The only programmatic path to set the field that `sort_kanban_by_rice_tool` reads as effort. The target role must be configured as **computable** in the project (Taiga admin → Members → Roles → "Compute story points for this role"); non-computable roles are rejected upfront with a 400 + `non_computable_roles` diagnostic, instead of letting Taiga's PATCH endpoint return its cryptic `Invalid role id` server-side rejection (which would otherwise surface as a generic 500 via this tool's exception wrapper).
- **`list_wiki_pages_tool`**: Lists wiki pages in a project.
- **`get_wiki_page_tool`**: Reads a wiki page by slug.
- **`create_wiki_page_tool`**: Creates a wiki page.
- **`update_wiki_page_tool`**: Updates a wiki page.
- **`whoami_tool`**: Returns the currently authenticated Taiga user.
- **`list_project_members_tool`**: Lists all members of a project with their roles (email opt-in). `email` returns only the member with that address, matched on the gravatar id, so it works without permission to read e-mails. Takes `fields` and `compact`.
- **`list_projects_tool`** (2.23.0): The projects you can see, optionally narrowed by `slug_prefix`, each with `i_am_admin`, `i_am_member` and your own `my_permissions`. Takes `fields` and `compact`.

Since 2.23.0 a write that Taiga refuses keeps Taiga's own code (for example 403 on a project where you may only read) instead of coming back as 500.

### Token-lean reads

Every byte a tool returns lands in the calling model's context. The read tools above take two
parameters (2.19.0) that keep that small:

- **`fields`**: a list of dotted paths, e.g. `["subject", "related.tasks.ref", "history.comment"]`.
  Lists are walked element by element. A path whose first part is not a key of the answer fails
  the call and names the valid keys. A requested key that an element lacks comes back as `null`.
  `get_entity_by_ref_tool` and `get_kanban_board_tool` fetch only what the paths need, so this
  saves Taiga requests too. With `fields`, the answer echoes the request as `query`.
- **`compact`**: single-line JSON, non-ASCII unescaped. Without `fields` it also drops nulls;
  requested nulls are kept, so "unassigned" stays distinguishable from "not asked for".

Measured on a Taiga project with ~1.6k user stories:

| Call | Answer | Time |
|---|---|---|
| One user story, default | 85.9 KB | 4.1 s |
| The same story, `fields` + `compact`, no history | 1.7 KB | 1.0 s |
| All open stories (`include_closed=False`), 1,484 cards | 85 KB | 17.8 s |
| Six statuses (`statuses=[...]`), 47 cards | 6.1 KB | 0.9 s |
| The same six statuses with `columns.cards.tasks.*`, 866 task summaries (2.20.0) | 89 KB | 1.7 s |
| The same six statuses with tasks plus `custom_attributes`, `last_activity_at` and `last_comment_at` for two users (2.20.0) | 103 KB | 6.2 s |

Without either parameter every answer is byte-identical to 2.18.

---

## Installation

```bash
pip install -U langchain-taiga
# with the in-chat file upload (MCP Apps drop zone) for the remote server:
pip install -U "langchain-taiga[apps]"
```

---

## Environment Variables

For direct LangChain tool use, the toolkit, and **stdio MCP mode** (single-user, local credentials):

```bash
export TAIGA_URL="https://taiga.xyz.org/"
export TAIGA_API_URL="https://taiga.xyz.org/"
export TAIGA_USERNAME="username"
export TAIGA_PASSWORD="pw"
export OPENAI_API_KEY="..."   # used by some tools' LLM-powered helpers
```

If `TAIGA_USERNAME` / `TAIGA_PASSWORD` are not set, the tools raise `ValueError` on call.

Remote MCP mode only: `TAIGA_MCP_DELETE_USER_IDS` (e.g. `5,20`) names the Taiga user ids that may use `delete_entity_by_ref_tool`; without it nobody can delete.

Optional: `TAIGA_SMALL_LLM_MODEL` overrides the model used to turn a natural-language query into search filters and to resolve member names (default `gpt-5.6-luna`). It is a classification step, not a reasoning one, so the smallest current tier is the default — set this to retune cost or latency without waiting for a release. Without `OPENAI_API_KEY` the package falls back to a local Ollama model and ignores this variable.

Optional: `TAIGA_SEARCH_DEADLINE` (seconds, default `180`) ends a `search_entities_tool` call that takes longer with an "incomplete" error. Keep it below the time your MCP client waits: a client that gives up does not tell the server, which would keep reading the project for nobody.

**Remote MCP mode is different** — see the [Remote Mode](#remote-mode-multi-tenant-oauth) section. There, end-users supply their own Taiga credentials interactively at the `<mcp-path>/oauth/login` form (e.g. `https://your-server/mcp/oauth/login`); only `TAIGA_API_URL`, `TAIGA_URL`, `TAIGA_MCP_BASE_URL`, and `OPENAI_API_KEY` are server-side env.

---

## Usage

### Direct Tool Usage

Each tool is a `@tool`-decorated function callable via `.invoke({...})`. A few representative examples:

```python
from langchain_taiga.tools.taiga_tools import (
    create_entity_tool,
    search_entities_tool,
    whoami_tool,
)

# Create — write
create_entity_tool.invoke({
    "project_slug": "my-project",
    "entity_type": "us",
    "subject": "Add /metrics endpoint",
    "status": "New",
    "description": "Prometheus-scrape-friendly text format.",
    "tags": ["backend", "observability"],
})

# Search — natural-language query, server-side caps + truncation flag in response
search_entities_tool.invoke({
    "project_slug": "my-project",
    "query": "open issues created after 2026-03-01",
    "entity_type": "issue",
    "max_results": 50,
})

# Whoami — verify auth wiring end-to-end
whoami_tool.invoke({})
```

For the full set of 27 tools see the list at the top of this README, the docstrings in [`taiga_tools.py`](./langchain_taiga/tools/taiga_tools.py), or just grab them all via the toolkit below.

### Using the Toolkit

You can also use `TaigaToolkit` to automatically gather both tools:

```python
from langchain_taiga.toolkits import TaigaToolkit

toolkit = TaigaToolkit()
tools = toolkit.get_tools()
```

## MCP Server

The package ships an MCP server powered by [`fastmcp`](https://pypi.org/project/fastmcp/). All 27 tools above are exposed as MCP tools without changing their behaviour. There are **two transport modes** with different auth models:

| Mode | Transport | Auth | Use case |
|---|---|---|---|
| **Stdio** | stdin/stdout | env-var credentials | One developer running locally — Claude Desktop, Claude Code, VSCode local |
| **Remote** | HTTP (streamable) | OAuth 2.1 + PKCE + DCR | Multi-tenant — claude.ai Custom Connectors, VSCode Web, hosted teams |

### Stdio Mode (single-user, local)

Run the server:

```bash
python -m langchain_taiga.mcp_server
```

Or without installing into your project (using [uv](https://docs.astral.sh/uv/)):

```bash
uv run --with langchain-taiga python -m langchain_taiga.mcp_server
```

The Taiga credentials come from the `TAIGA_USERNAME` / `TAIGA_PASSWORD` env vars set in the wrapping process. All requests use the same single user.

#### VSCode

Add the following to your `.vscode/mcp.json` (or via the VSCode MCP settings UI):

```json
{
  "servers": {
    "taiga": {
      "command": "uv",
      "args": [
        "run",
        "--with",
        "langchain-taiga",
        "python",
        "-m",
        "langchain_taiga.mcp_server"
      ],
      "env": {
        "TAIGA_API_URL": "${input:taiga_api_url}",
        "TAIGA_URL": "${input:taiga_url}",
        "TAIGA_USERNAME": "${input:taiga_username}",
        "TAIGA_PASSWORD": "${input:taiga_password}"
      }
    }
  },
  "inputs": [
    {
      "id": "taiga_api_url",
      "type": "promptString",
      "description": "Taiga API URL (e.g. https://api.taiga.io)",
      "password": false
    },
    {
      "id": "taiga_url",
      "type": "promptString",
      "description": "Taiga Web URL (e.g. https://tree.taiga.io)",
      "password": false
    },
    {
      "id": "taiga_username",
      "type": "promptString",
      "description": "Taiga Username",
      "password": false
    },
    {
      "id": "taiga_password",
      "type": "promptString",
      "description": "Taiga Password",
      "password": true
    }
  ]
}
```

#### Claude Code

Add the Taiga MCP server via the CLI:

```bash
claude mcp add taiga -- uv run --with langchain-taiga python -m langchain_taiga.mcp_server
```

This adds the server to your project's `.claude/mcp.json`. Make sure the Taiga environment variables are set in your shell, or pass them explicitly:

```bash
claude mcp add taiga -e TAIGA_API_URL=https://api.taiga.io -e TAIGA_URL=https://tree.taiga.io -e TAIGA_USERNAME=your_user -e TAIGA_PASSWORD=your_pass -- uv run --with langchain-taiga python -m langchain_taiga.mcp_server
```

Alternatively, add the entry manually to `.claude/mcp.json`:

```json
{
  "mcpServers": {
    "taiga": {
      "command": "uv",
      "args": [
        "run",
        "--with",
        "langchain-taiga",
        "python",
        "-m",
        "langchain_taiga.mcp_server"
      ],
      "env": {
        "TAIGA_API_URL": "https://api.taiga.io",
        "TAIGA_URL": "https://tree.taiga.io",
        "TAIGA_USERNAME": "your_user",
        "TAIGA_PASSWORD": "your_pass"
      }
    }
  }
}
```

#### Claude Desktop / GitHub Copilot Chat

Add a similar entry to your MCP configuration, pointing to
`uv run --with langchain-taiga python -m langchain_taiga.mcp_server`.

---

### Remote Mode (multi-tenant, OAuth)

Run the server as a long-lived HTTP service:

```bash
TAIGA_API_URL=https://taiga.example.org \
TAIGA_URL=https://taiga.example.org \
TAIGA_MCP_BASE_URL=https://mcp.example.org/mcp \
OPENAI_API_KEY=sk-... \
langchain-taiga-mcp-remote
```

The server speaks MCP over the streamable-HTTP transport at the URL given by `TAIGA_MCP_BASE_URL` and implements:

- **OAuth 2.1 + PKCE (S256)** — `/authorize`, `/token`
- **OAuth 2.1 refresh-token rotation with reuse-detection** (2.5.0+) — connected MCP clients (claude.ai, VSCode, Claude Desktop) stay authenticated across hours without forcing the user back through the OAuth flow. Each refresh rotates the token; a replayed refresh token revokes the entire token family per OAuth 2.1 best practice for public clients.
- **RFC 7591 Dynamic Client Registration** — `/register`
- **RFC 8414 / RFC 9728 discovery docs** — `/.well-known/oauth-authorization-server[/<mcp-path>]` and `/.well-known/oauth-protected-resource[/<mcp-path>]`
- **A login form** at `<mcp-path>/oauth/login` where each user signs in with their own Taiga credentials. The Taiga JWT is then carried per-request via the MCP `AccessToken` claims and used by every tool call — so two users connected to the same server see only their own projects.

OAuth state lives in-process (per-pod in-memory dict). For production, run a single replica; users re-authorize after a Helm deploy or pod restart (refresh tokens are wiped along with everything else).

#### Connecting clients to a remote server

| Client | How to connect |
|---|---|
| **claude.ai** | Settings → Connectors → Add custom connector → URL `https://your-server/mcp` → sign in with Taiga creds. [Anthropic docs](https://support.anthropic.com/en/articles/11175166-getting-started-with-custom-connectors-using-remote-mcp). |
| **VSCode (stable + Insiders + Web)** | MCP UI → "Add server" → HTTP → `https://your-server/mcp`. DCR runs automatically; the redirect URIs (`vscode.dev/redirect`, `insiders.vscode.dev/redirect`, `127.0.0.1:<port>`) are pre-allowed by the server's allowlist. |
| **Google Antigravity** | Add HTTP server `https://your-server/mcp` (`agy mcp add --type http taiga https://your-server/mcp` or `mcp_config.json`). DCR runs automatically; both local (`antigravity.google/oauth-callback`) and Remote Agents (`antigravity.google.com/oauth/callback`) redirect URIs are pre-allowed. |
| **Claude Desktop** | MCP config: `"transport": {"type": "http", "url": "https://your-server/mcp"}` |
| **MCP Inspector** | `npx @modelcontextprotocol/inspector` → URL `https://your-server/mcp` → "Quick OAuth Flow" |

---

## Tests

The CI-aligned command (matches `make test` in CI):

```bash
make test
# expands to:
poetry run pytest --disable-socket --allow-unix-socket tests/unit_tests/
```

The `--disable-socket` flag blocks real network calls — the unit tests rely on it being on. Running `pytest` without it can hide tests that accidentally talk to live services.

---

## License

[MIT License](./LICENSE)

---

## Further Documentation

- **`AGENTS.md`** in this repo — onboarding for AI coding assistants and humans (test command, CI flow, MCP-SDK gotchas, architecture pointers).
- Tool docstrings in [`langchain_taiga/tools/taiga_tools.py`](./langchain_taiga/tools/taiga_tools.py).
- [`TaigaToolkit`](./langchain_taiga/toolkits.py).
- Remote OAuth bridge entry point: [`langchain_taiga/remote_server.py`](./langchain_taiga/remote_server.py).
- Official Taiga Developer Docs: <https://docs.taiga.io/api.html>.
- [LangChain GitHub](https://github.com/langchain-ai/langchain) for general LangChain usage.
- [Model Context Protocol](https://modelcontextprotocol.io/) spec.