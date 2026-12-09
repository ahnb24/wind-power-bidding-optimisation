# Project instructions

- Verify archive coverage and market rules with provider documentation and small historical samples.
- Treat weather reference, availability and valid times as separate coordinates or fields. Use UTC for joins and Europe/London for settlement-day boundaries.
- Keep raw data, credentials and environment caches outside version control.
- Use the committed dependency lock. Run `uv run --locked pytest` and `uv run --locked ruff check .` for code changes.
- Run bounded HPC work through the site scheduler. Keep compute jobs independent of data retrieval where possible.
- Update the project state files after each milestone. Record missing data, assumptions, blocked checks and empirical outcomes.
