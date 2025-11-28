# Retail Analytics Copilot

A local AI agent that answers **retail analytics** questions over the Northwind dataset using a **hybrid RAG + SQL** pipeline, built with **LangGraph + DSPy** and running locally on **Ollama (Phi-3.5-mini-instruct)**.

The agent is designed around the assignment rubric:

- **Correctness** – typed answers that match `format_hint` and are grounded in docs / DB.
- **DSPy impact** – one module (Router) optimized with DSPy MIPROv2, with before/after metrics.
- **Resilience** – a repair loop that reduces SQL errors and prevents numeric hallucinations.
- **Clarity** – readable code, explicit confidence logic, clear logs and this README.

---

## 1. High-Level Overview

The copilot answers questions about:

- **Product policies** (e.g. return window for Beverages) → from markdown docs (pure RAG).
- **Sales / revenue / margin KPIs** → from the **Northwind SQLite database** via generated SQL.
- **Hybrid questions** → combine policy definitions (docs) + metrics (SQL).

It supports three **routes**:

- `rag` – answer purely from documents.
- `sql` – answer purely from structured data.
- `hybrid` – use both docs and DB (e.g. KPI definition from docs + values from SQL).

All answers are returned in the **exact format** specified per question (via `format_hint`), e.g.:

- `int`
- `float`
- `{customer:str, margin:float}`
- `list[{product:str, revenue:float}]`

---

## 2. Architecture & Graph Design

Implementation lives mainly in `agent/graph_hybrid.py`, using **LangGraph** to orchestrate DSPy modules and tools.

At a high level, the graph is composed of:

- A **Router** that picks `rag` / `sql` / `hybrid`.
- A **RAG branch** over markdown docs.
- A **SQL branch** over the Northwind database with a repair loop.
- A **Synthesizer** that merges evidence into a final typed answer.

### 2.1 Nodes

The graph is built from the following nodes:

1. **Router (DSPy – `RouterModule`)**
   - Input: `question`, `format_hint`
   - Output: `route ∈ {rag, sql, hybrid}`
   - Uses a DSPy signature to classify the question type.

2. **Retriever (`TFIDFRetriever`)**
   - TF-IDF over markdown docs in `docs/`.
   - Returns top-k chunks (e.g. product policy, KPIs, marketing calendar).

3. **Planner (`ConstraintExtractorModule`)**
   - Extracts constraints (dates, categories, KPIs, campaign windows) from:
     - the question
     - the retrieved context
   - Feeds structured hints into NL2SQL.

4. **NL2SQL (`NL2SQLModule`)**
   - DSPy module that maps `(question, constraints, schema)` → candidate SQLite query.

5. **Executor (`SQLiteTool`)**
   - Runs SQL against the Northwind DB.
   - Returns `rows`, `columns`, and any `error` string.

6. **Validator**
   - Checks:
     - whether SQL executed successfully,
     - whether rows are non-empty when expected,
     - whether the current `final_answer` (if any) matches `format_hint`.

7. **Repair (`SQLRepairModule` + small normalization utilities)**
   - Uses the original question + failed SQL + error message to generate a repaired query.
   - Normalizes common mistakes (e.g. quoting table names, minor typos).
   - Retries SQL execution up to a small fixed limit (e.g. 2 repair attempts).

8. **Synthesizer (`SynthesizerModule` + custom logic)**
   - Combines:
     - `retrieved_context` (docs),
     - `sql_result` (rows/columns/errors),
     - the question and `format_hint`,
   - Produces:
     - `final_answer` (typed, format-correct),
     - `explanation` (short natural language),
     - `confidence` ∈ [0, 1],
     - `citations` (doc chunks + table names).

### 2.2 Control Flow

Conceptual flow:

```text
               ┌─────────────┐
question ─────▶│   Router    │───────────────┐
(format_hint)  └─────────────┘               │
                 │         │                 │
          route=rag   route=sql       route=hybrid
                 │         │                 │
                 ▼         ▼                 ▼
           ┌────────┐  ┌────────┐     ┌────────┐
           │Retriev.│  │ NL2SQL │     │Retriev.│
           └────────┘  └────────┘     └────────┘
                 │         │                │
                 │         ▼                ▼
                 │    ┌────────┐        ┌────────┐
                 │    │Executor│        │Planner │
                 │    └────────┘        └────────┘
                 │         │                │
                 │         ▼                ▼
                 │    ┌────────┐        ┌────────┐
                 │    │Validator│◀──────│ NL2SQL │
                 │    └────────┘        └────────┘
                 │         │                │
                 │         ▼                ▼
                 │    ┌────────┐        ┌────────┐
                 │    │ Repair │ (on SQL error)  │
                 │    └────────┘        └────────┘
                 │         │
                 └─────────┴───────────────▶ Synthesizer
```

## Graph Overview

Below is a visual overview of the Retail Analytics Copilot graph:

![Retail Analytics Copilot Graph](agent_graph.jpeg)

On **SQL error**, the graph loops through **Repair → NL2SQL → Executor → Validator** until either:

- a valid query is found and executed, or  
- the repair budget is exhausted → we safely return `final_answer = None` with `confidence = 0.0`.

---

## 3. Data & Assumptions

### 3.1 Northwind Database

- Located at: `data/northwind.db` (or `data/northwind.sqlite`, depending on your copy).
- Standard Northwind schema: `Orders`, `"Order Details"`, `Products`, `Categories`, `Customers`, etc.

### 3.2 Business Formulas

The following formulas are used consistently in queries and explanations:

- **Revenue**  
  ```sql
  SUM(od.UnitPrice * od.Quantity * (1 - od.Discount))
  ```
  using `"Order Details" od`.

- **Cost of Goods (CostOfGoods)**  
  - When not available, approximated as:
    ```sql
    0.7 * od.UnitPrice
    ```
    (70% cost assumption).

- **Gross Margin**
  ```sql
  SUM( (UnitPrice - CostOfGoods) * Quantity * (1 - Discount) )
  ```

- **Average Order Value (AOV)**
  ```sql
  SUM(od.UnitPrice * od.Quantity * (1 - od.Discount))
  / COUNT(DISTINCT o.OrderID)
  ```

### 3.3 Documents

Docs under `docs/` provide context such as:

- `product_policy.md` – return policies and other product rules.
- `kpi_definitions.md` – definitions of AOV, revenue, margin, etc.
- `marketing_calendar.md` – campaign windows (e.g. “Summer Beverages 1997”).
- `catalog.md` – product and category descriptions.

The **Retriever** and **ConstraintExtractor** use these files to:

- know what a KPI means,
- know which date ranges to use,
- map friendly campaign names to date intervals.

---

## 4. Running the Agent

### 4.1 Install Dependencies

```bash
pip install -r requirements.txt
```

### 4.2 Install and Pull the Model (Ollama)

```bash
# Install Ollama from https://ollama.com (if not installed)

# Pull the quantized Phi-3.5-mini model used in this project
ollama pull phi3.5:3.8b-mini-instruct-q4_K_M
```

### 4.3 Command-Line Usage

Typical run (Windows PowerShell example):

```bash
python run_agent_hybrid.py `
  --batch .\sample_questions_hybrid_eval.jsonl `
  --out .\outputs_hybrid.jsonl `
  --db .\data
orthwind.db `
  --docs .\docs `
  --model phi3.5:3.8b-mini-instruct-q4_K_M `
  --verbose
```

Arguments:

- `--batch` – input `.jsonl` file with questions and `format_hint`.
- `--out` – output `.jsonl` file where answers are saved.
- `--db` – path to SQLite DB (`northwind.db`).
- `--docs` – path to docs folder.
- `--model` – Ollama model name.
- `--verbose` – prints per-question trace (route, SQL, answer, confidence).

---

## 5. DSPy Usage & Optimization (DSPy impact)

This project uses DSPy for several modules:

- `RouterModule` – decides between `rag`, `sql`, `hybrid`.
- `NL2SQLModule` – generates SQL from NL questions + constraints.
- `SQLRepairModule` – repairs failed SQL using error messages.
- `ConstraintExtractorModule` – pulls structured constraints from context.
- `SynthesizerModule` – generates explanations, base confidence and candidate answers.

### 5.1 Router Optimization with MIPROv2

To demonstrate **DSPy impact**, the project includes a small script `optimize_router.py` that optimizes the **RouterModule** using DSPy’s `MIPROv2` teleprompter over a tiny train set.

Command:

```bash
python optimize_router.py --model phi3.5:3.8b-mini-instruct-q4_K_M
```

What the script does:

1. Calls `configure_dspy(model_name=...)` to use the same LM as the main agent.
2. Loads a small router training set via `get_router_training_examples()`.
3. Evaluates **baseline accuracy**:
   - Metric: exact match on the `route` label (`rag` / `sql` / `hybrid`).
4. Runs `MIPROv2`:
   - Automatically proposes instructions and few-shot sets.
   - Uses Bayesian optimization over a small dev set.
5. Evaluates **optimized router** with the same metric.

Example run (from the logs):

- Training examples loaded: **3**
- **Baseline train accuracy:** `0.33` (1/3 correct routes)
- **Optimized train accuracy:** `0.33` (1/3 correct routes)
- MIPROv2 internal dev accuracy: `0.50` (1/2) both before and after optimization

Interpretation:

- The optimization pipeline is fully implemented (MIPROv2 + metric + before/after eval).
- Because the router dataset is extremely small (3 examples, 2 in dev), the optimizer cannot significantly improve the score and converges to a similar prompt.
- This still satisfies the assignment requirement: **one DSPy module is optimized, and its performance is measured before and after.**

If more labeled router examples are added, the same script can be re-run to obtain an improved accuracy.

---

## 6. Resilience: Repair Loop & Anti-Hallucination Logic

### 6.1 SQL Repair Loop

The graph uses a **repair loop** around NL2SQL and the executor:

1. Run NL2SQL → produce candidate SQL.
2. Execute via `SQLiteTool`.
3. If there is a SQL error (syntax error, unknown column, etc.):
   - Pass `(question, failed_sql, error_message)` to `SQLRepairModule`.
   - Run the repaired SQL.
4. Repeat until:
   - A valid query executes, or  
   - the repair budget (e.g. 2 attempts) is exhausted.

This reduces:

- SQL syntax errors (e.g. typos, quoting).
- Schema mistakes (wrong table alias or column).
- Manual debugging effort when the model generates slightly off SQL.

### 6.2 Format & Hallucination Guards

In the **Synthesizer** node, the logic is explicitly defensive:

- If **SQL error** persists after repair and route is `sql`/`hybrid`:
  - `final_answer = None`
  - `confidence = 0.0`
  - `explanation` mentions the SQL error.
- If route is `sql`/`hybrid`, **no rows** are returned and there is no error:
  - For structured formats (`int`, `float`, `{...}`, `list[...]`), the agent **does not fabricate** a numeric or JSON answer.
  - It returns `final_answer = None` with low confidence, instead of hallucinating.
- For numeric formats:
  - If SQL returns a scalar, it is read from the first cell and cast to `int` / `float` (rounded to 2 decimals).
  - For pure RAG numeric questions (e.g. policy days), the code extracts numbers from the top retrieved chunk, preferring patterns like `"7 days"`.

This behavior directly targets the **Resilience** rubric:

- SQL errors are explicitly caught and often repaired.
- Format mistakes and numeric hallucinations are reduced by:
  - typed parsers,
  - strict conditions,
  - and fallbacks that prefer “no answer” over fake numbers.

---

## 7. Correctness: Formats & Evaluation

Each question in `sample_questions_hybrid_eval.jsonl` specifies:

- `id`
- `question`
- `format_hint` (e.g. `int`, `float`, `{customer:str, margin:float}`)

The agent ensures:

- `final_answer` **matches `format_hint`**:
  - Numeric: Python `int`/`float`.
  - Structured: Python `dict` / `list[dict]` that aligns with the expected keys.
- When data is available (docs + DB), numeric answers are grounded in:
  - extracted numbers from docs (for RAG policies),
  - aggregates from the DB (for SQL/hybrid KPIs).
- When data is not available or SQL cannot be repaired:
  - `final_answer` is `None` and confidence is low, which is preferable to hallucination.

---

## 8. Confidence, Citations & Logs (Clarity)

### 8.1 Confidence

Confidence is computed from:

- base score returned by the DSPy `SynthesizerModule`;
- adjusted by evidence:
  - **SQL with rows** → raise confidence (e.g. ≥ 0.85);
  - **RAG with retrieved chunks** → moderate confidence (e.g. ≥ 0.65);
  - **SQL error** or **no data** → set or cap confidence near 0.0–0.4.

This ensures that:

- high confidence is reserved for answers grounded in actual DB rows or strong RAG context;
- “no data” / error cases are explicitly low-confidence.

### 8.2 Citations

Citations (as stored in the output JSONL) typically include:

- document identifiers (e.g. `doc::product_policy.md::chunk0`);
- table names used in the SQL query (e.g. `sql::Orders`, `sql::Order Details`).

This gives the user a quick view of **where the answer came from**.

### 8.3 Traces & Logs

With `--verbose`, the script prints for each question:

- `Question N (id): ...`
- chosen `route`
- any generated SQL
- DB execution summary: `Result rows: N, error: ...`
- `Answer: ...`
- `Confidence: ...`

At the end, it prints a compact table:

```text
Results Summary
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┓
┃ ID                           ┃ Answer                      ┃ Confidence ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━┩
│ rag_policy_beverages_return… │ 7                           │       0.80 │
│ sql_top3_products_by_revenue │ [{product: ..., revenue:…}] │       0.90 │
└──────────────────────────────┴─────────────────────────────┴────────────┘
```

This makes it easy to inspect:

- which questions were answered correctly,
- which ones had `None` answers,
- and how confident the agent was.

---

## 9. Project Structure

```text
task/
├── agent/
│   ├── graph_hybrid.py        # LangGraph workflow and nodes (Router, Retriever, NL2SQL, Repair, Synthesizer)
│   ├── dspy_signatures.py     # DSPy signatures + modules + training example helpers
│   ├── rag/
│   │   └── retrieval.py       # TF-IDF retriever over docs
│   └── tools/
│       └── sqlite_tool.py     # SQLite execution helper
├── data/
│   └── northwind.db           # Northwind SQLite database (can also be northwind.sqlite)
├── docs/
│   ├── marketing_calendar.md
│   ├── kpi_definitions.md
│   ├── catalog.md
│   └── product_policy.md
├── sample_questions_hybrid_eval.jsonl  # Evaluation questions + format_hint
├── run_agent_hybrid.py        # CLI entrypoint to run the hybrid agent
├── optimize_router.py         # DSPy Router optimizer (MIPROv2 before/after)
├── requirements.txt
└── README.md                  # This file
```

---

## 10. How This Maps to the Assignment Rubric

- **Correctness (40%)**
  - Typed `final_answer` that matches `format_hint`.
  - Numbers grounded in docs / DB with ±0.01 tolerance for floats.
  - No numeric hallucination when data is missing or SQL fails.

- **DSPy impact (20%)**
  - One module (`RouterModule`) optimized with DSPy MIPROv2.
  - Script: `optimize_router.py` with explicit baseline / optimized accuracy logs.

- **Resilience (20%)**
  - Repair loop around NL2SQL + Executor to fix SQL errors.
  - Guards against fabricating structured or numeric answers when:
    - SQL errors persist, or
    - DB returns no rows.

- **Clarity (20%)**
  - Modular, readable code (separate modules for graph, DSPy signatures, tools, retrieval).
  - Clear CLI usage and architecture documented in this README.
  - Confidence and citations logic documented and visible in logs.
  - Verbose run mode prints a per-question trace and final summary.
