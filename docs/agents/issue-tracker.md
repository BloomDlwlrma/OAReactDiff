# Issue tracker: GitHub

Issues and specs for `BloomDlwlrma/OAReactDiff` live as GitHub issues. Use the `gh` CLI for all operations.

> **Fork reminder.** `BloomDlwlrma/OAReactDiff` is a fork of `chenruduan/OAReactDiff`. `gh` defaults to the upstream parent when it cannot infer the repo from a clone, so **always pass `--repo BloomDlwlrma/OAReactDiff` on every `gh` command** and confirm the target before the first write with `gh repo view BloomDlwlrma/OAReactDiff --json nameWithOwner`. Never file issues against `chenruduan/OAReactDiff` unless explicitly asked.

## Conventions

- **Create an issue**: `gh issue create --repo BloomDlwlrma/OAReactDiff --title "..." --body-file <path>`. On Windows PowerShell 5.1, use `--body-file` for multi-line bodies (never heredocs).
- **Read an issue**: `gh issue view <number> --repo BloomDlwlrma/OAReactDiff --json number,title,body,labels,comments`.
- **List issues**: `gh issue list --repo BloomDlwlrma/OAReactDiff --state open --json number,title,body,labels,comments --jq '[.[] | {number, title, body, labels: [.labels[].name], comments: [.comments[].body]}]'` with appropriate `--label` and `--state` filters.
- **Make an issue a sub-issue of a parent**: `gh issue create --repo BloomDlwlrma/OAReactDiff --parent <parent> ...`, or `gh issue edit <parent> --repo BloomDlwlrma/OAReactDiff --add-sub-issue <child>` afterwards (`gh` 2.94+). Older `gh`: `gh api --method POST repos/BloomDlwlrma/OAReactDiff/issues/<parent>/sub_issues -F sub_issue_id=<child-db-id>` (numeric database id from `gh api repos/BloomDlwlrma/OAReactDiff/issues/<n> --jq .id`). Without sub-issues, put `Part of #<parent>` at the top of the child body.
- **Blocking**: GitHub's **native issue dependencies**, the canonical, UI-visible representation. Add an edge with `gh issue create --repo BloomDlwlrma/OAReactDiff --blocked-by <n>,<n> ...` or `gh issue edit <child> --repo BloomDlwlrma/OAReactDiff --add-blocked-by <blocker>` (`gh` 2.94+). Older `gh`: `gh api --method POST repos/BloomDlwlrma/OAReactDiff/issues/<child>/dependencies/blocked_by -F issue_id=<blocker-db-id>`, where `<blocker-db-id>` is the blocker's numeric **database id** (`gh api repos/BloomDlwlrma/OAReactDiff/issues/<n> --jq .id`, _not_ the `#number` or `node_id`). Where dependencies aren't available, fall back to a `Blocked by: #<n>, #<n>` line at the top of the child body. A ticket is unblocked when every blocker is closed.
- **Count open blockers**: `gh api repos/BloomDlwlrma/OAReactDiff/issues/<n> --jq .issue_dependencies_summary.blocked_by` (open blockers only; 0 means startable). `gh issue view <n> --repo BloomDlwlrma/OAReactDiff --json blockedBy` also lists closed blockers, so filter it: `--jq '[.blockedBy.nodes[] | select(.state == "OPEN")] | length'`.
- **Comment on an issue**: `gh issue comment <number> --repo BloomDlwlrma/OAReactDiff --body-file <path>` (or `--body "..."` for single-line comments).
- **Apply / remove labels**: `gh issue edit <number> --repo BloomDlwlrma/OAReactDiff --add-label "..."` / `--remove-label "..."`.
- **Close**: post the explanation with `gh issue comment <number> --repo BloomDlwlrma/OAReactDiff --body-file <path>`, then `gh issue close <number> --repo BloomDlwlrma/OAReactDiff`. On an already-closed issue, `gh issue close --comment` drops the comment and still exits 0.

File issues only into `BloomDlwlrma/OAReactDiff`. Never open pull requests from automation unless a ticket explicitly asks for one; this fork does not use PRs as a request surface.

## Pull requests as a triage surface

**PRs as a request surface: no.** _(Set to `yes` if this repo treats external PRs as feature requests; `/triage` reads this flag.)_

When set to `yes`, PRs run through the same labels and states as issues, using the `gh pr` equivalents:

- **Read a PR**: `gh pr view <number> --repo BloomDlwlrma/OAReactDiff`, then `gh pr view <number> --comments`, and `gh pr diff <number>` for the diff.
- **List external PRs for triage**: `gh api --paginate 'repos/BloomDlwlrma/OAReactDiff/pulls?state=open' --jq '.[] | select(.author_association | IN("OWNER","MEMBER","COLLABORATOR") | not) | {number, title, author: .user.login, author_association, labels: [.labels[].name]}'`.
- **Comment / label / close**: `gh pr comment`, `gh pr edit --add-label`/`--remove-label`, `gh pr close`.

GitHub shares one number space across issues and PRs, so a bare `#42` may be either: resolve with `gh pr view 42` and fall back to `gh issue view 42`.

## When a skill says "publish to the issue tracker"

Create a GitHub issue in `BloomDlwlrma/OAReactDiff`.

## When a skill says "fetch the relevant ticket"

Read it as in **Read an issue** above.

## Wayfinding operations

Used by `/wayfinder`. The **map** is a single issue with **child** issues as tickets.

- **Map**: a single issue labelled `wayfinder:map`, holding the Notes / Decisions-so-far / Fog body. `gh issue create --repo BloomDlwlrma/OAReactDiff --label wayfinder:map`.
- **Child ticket**: an issue linked to the map as a GitHub sub-issue (see **Make an issue a sub-issue of a parent**). Where sub-issues aren't enabled, add the child to a task list in the map body and put `Part of #<map>` at the top of the child body. Labels: `wayfinder:<type>` (`research`/`prototype`/`grilling`/`task`). Once claimed, the ticket is assigned to the driving dev. Never apply triage labels to Wayfinder maps or tickets.
- **Blocking**: see **Blocking** under Conventions.
- **Frontier query**: list the map's open sub-issues with no assignee and no open blocker, in map order; the first wins. `gh api --paginate repos/BloomDlwlrma/OAReactDiff/issues/<map>/sub_issues --jq '.[] | select(.state == "open" and (.assignees | length) == 0 and .issue_dependencies_summary.blocked_by == 0) | "#\(.number) \(.title)"'`. Without sub-issues, read the children from the map's task list instead, and drop any with an assignee or an open issue in its `Blocked by` line.
- **Claim**: `gh issue edit <n> --repo BloomDlwlrma/OAReactDiff --add-assignee "@me"`, the session's first write.
- **Resolve**: `gh issue comment <n> --repo BloomDlwlrma/OAReactDiff --body-file <path>`, then `gh issue close <n> --repo BloomDlwlrma/OAReactDiff`, then add a context pointer (gist + link) under the map's `## Decisions so far` heading.
