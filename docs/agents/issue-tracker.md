# Issue tracker: GitHub

Issues and specs live in [Throwbias/iaais](https://github.com/Throwbias/iaais/issues).
Run `gh` from the repository root. Verify the target with `gh repo view --json nameWithOwner`.
If the sandbox cannot see the existing CLI login, use the normal command approval flow; no token belongs in the repository.

- Fetch a ticket: `gh issue view <number> --json number,title,body,labels,comments`.
- List open tickets: `gh issue list --state open`.
- Publish a spec or ticket: `gh issue create --repo Throwbias/iaais --title "<title>" --body-file <file>`.
- Use native sub-issues and blocking dependencies when available. Otherwise record
  `Part of #<parent>` and `Blocked by: #<blocker>` at the top of the ticket body.
  A ticket is unblocked when all its blockers are closed.
- When closing a ticket, comment with the outcome first, then close it.

**PRs as a request surface: no.**
