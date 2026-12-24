# PaperTriage

Screen research abstracts from a Zotero RIS export with a local Ollama model. Every paper stops for a human decision. The export keeps the proposed outcome, evidence, final decision and reviewer justification together.

## Run on Windows with Python 3.12

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m unittest -v
.\.venv\Scripts\python triage.py --demo --out demo.jsonl
```

The offline demo uses phrase matching on two synthetic abstracts. Expect an include proposal followed by an uncertain one. Enter include, exclude or defer, then a reason. Enter quit at a decision prompt and repeat the command to resume.

## Screen a collection

Start Ollama locally and export your references with abstracts as UTF-8 RIS.

```powershell
ollama pull qwen2.5:3b
.\.venv\Scripts\python triage.py papers.ris --criterion "Evaluates a retrieval system" --criterion "Reports recall" --out results.jsonl
```

## How it works

1. Remove identical DOI, title and abstract tuples.
2. LangGraph dispatches one worker per criterion with at most two running at once. A LangChain prompt and Pydantic schema constrain each reply.
3. Reject unsupported quotes. An explicit negative proposes exclusion. Unanimous support proposes inclusion. Other cases remain uncertain.
4. LangGraph interrupts before finalization. SQLite preserves progress across processes.
5. Export one JSON object per paper after all decisions. Existing exports are protected from overwriting.

A matching quotation proves only that the words occur in the abstract. Verify meaning, negation and context manually. Missing abstracts need full-text review. Model accuracy has not been benchmarked.

Checkpoints are keyed by paper content, criteria and model name. Completed decisions, including defer, are reused. Run in a fresh working directory for an independent review. Keep reviews.sqlite, exports and RIS files private. They contain unencrypted source text and notes.
