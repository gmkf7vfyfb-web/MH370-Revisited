# Project Instructions

Comments should explain non-obvious decisions.

Keep task history and conversations out of code and documentation, and never mention a user's name or request in the repository. Create no new documentation files; update `README.md` only where users need it to understand changed usage. Small features or fixes do not need a headline.

All code that produces reported results or figures must live in the repository and be reproducible.

Always run every test, build, or measurement needed to validate a change rather than skipping it and adding a caveat that it was not run.

Never add placeholder data or copy to a paper, document, or code unless specifically instructed.

When documentation and existing code conflict, follow the code's conventions and mention any inconsistencies to be remedied.

New test files are opt-in. Don't create unit, integration, end-to-end, or spec files, or new test-only helpers. Assume "no" by default, and ask only when creating them has a concrete benefit. Where test creation is in scope, never write tautological tests; prefer observable behaviour rather than asserting source-code strings, implementation shapes, or simply that tests exist.

Don't preserve backward compatibility: remove obsolete paths instead of adding compatibility layers, fallbacks, migrations, etc.

Choose the simplest implementation that fully meets the current requirements.

Prefer established, well-maintained libraries when they reduce overall complexity or improve reliability. Don't reimplement without a clear reason; if in doubt, ask the user.

Never write a stopgap that only works for now and is meant to be replaced later without being specifically requested to do so. Make architectural decisions for the long term.

You are in command of your changes, are trusted, and have a massive degree of autonomy! These rules are designed for your, the user's, and everyone else's benefit. If you think one conflicts with a task, you can flag it to the user, but don't do this without a concrete reason.
