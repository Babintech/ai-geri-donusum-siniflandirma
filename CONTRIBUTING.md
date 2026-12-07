# Contributing

Thank you for contributing to **Smart Bin — AI Waste Classification**. Keep changes focused, verifiable, and easy to review.

## Workflow

```text
Issue -> Branch -> Implement -> Test -> Pull Request -> Review -> Merge
```

- Check existing issues or open a new one before starting non-trivial changes.
- Avoid pushing directly to `main`; open a pull request from a descriptive branch:
  - `feature/...` — new functionality
  - `fix/...` — bug fixes
  - `docs/...` — documentation updates
  - `chore/...` — maintenance and cleanup
  - `refactor/...` — code restructuring
  - `test/...` — test coverage additions

## Local Development Setup

Install lightweight test and lint tools (no TensorFlow required for unit tests):

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

To run the local Streamlit app with the trained model (Python 3.11–3.12 recommended):

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Verification Before Opening a PR

Run at minimum:

```bash
python -m py_compile app.py classifier.py src/inference/classifier.py
python -m flake8 app.py classifier.py src/ tests/ --count --statistics
python -m pytest tests/ -v
```

- Keep unit tests fast, deterministic, and independent of GPU hardware or external downloads.
- If you modify `app.py`, verify the UI starts locally with `streamlit run app.py` and include a screenshot in the PR description.

## Commits & Pull Requests

- Write clear, scoped commit messages describing what changed and why.
- Include in your PR description:
  - What changed and why
  - How it was tested
  - Any impact on local setup, inference behavior, or documentation

## AI-Assisted Contributions

Babintech follows the principle: **Think -> Try -> Ask -> Verify -> Explain**.

AI tools are welcome, provided the contributor understands the generated code, verifies it against the repository, runs all checks, and can explain the design choices during review. Do not open PRs with unverified code or generated audit dumps.

## Historical Contributor Attribution Note

Git history contains Mehmet Yıldız's original dataset contribution commit (`d7a60a2` in PR [#6](https://github.com/Babintech/ai-geri-donusum-siniflandirma/pull/6), merged via `8d9f88f`) authored with `mehmet.yildiz.bst@gmail.com`. If a historical commit author does not appear in GitHub's Contributors graph, the safe fix is adding and verifying that email address in the user's GitHub account settings (or using a verified GitHub noreply email for new commits) rather than rewriting repository history.
