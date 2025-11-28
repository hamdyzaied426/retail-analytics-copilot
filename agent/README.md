# `agent/` – Retail Analytics Copilot (Agent Layer)

This folder is responsible for **the agent logic**:
- how the question flows through the graph,
- how DSPy calls the LLM,
- how the SQLite database is queried,
- how the final answer / confidence / citations are produced.

The core idea:  
User Question → Router → (RAG / SQL / Hybrid) → Fix errors if encountered → Synthesizer → Final Answer.
Below is a detailed walkthrough of the **main modules and all important functions/classes**.

> ⚠️ Note: Depending on your layout, these files may live directly under `agent/`
> (e.g. `agent/graph_hybrid.py`, `agent/dspy_signatures.py`, `agent/tools/sqlite_tool.py`),
> and `run_agent_hybrid.py` stays at the project root.


## 1. `graph_hybrid.py` – LangGraph workflow for Hybrid RAG + SQL

This file wires everything together using **LangGraph**.

### 1.1 Imports & basic types

```python
1  """LangGraph implementation for the Retail Analytics Copilot."""
2  import json, re
3  from datetime import datetime
4  from typing import TypedDict, Literal, Optional, Any
5  from dataclasses import dataclass, field

8  from langgraph.graph import StateGraph, END

10 from .dspy_signatures import (...)
18 from .rag.retrieval import TFIDFRetriever
19 from .tools.sqlite_tool import SQLiteTool
```

- Lines 1–8: imports for JSON, regex, dates, typing, dataclasses, and LangGraph.
- Line 10–16: import the DSPy modules (`RouterModule`, `NL2SQLModule`, `SQLRepairModule`, `SynthesizerModule`, `ConstraintExtractorModule`) and `configure_dspy`.
- Line 18: import the TF‑IDF retriever (RAG).
- Line 19: import the SQLite tool.


### 1.2 `AgentState` TypedDict

```python
22 class AgentState(TypedDict):
23     question: str
24     format_hint: str
26     route: str
27     reasoning: str
28     constraints: dict
29     retrieved_chunks: list[dict]
30     retrieval_scores: list[float]
31     sql_query: str
32     sql_result: dict
33     sql_explanation: str
34     repair_count: int
35     max_repairs: int
36     final_answer: Any
37     explanation: str
38     confidence: float
39     citations: list[dict]
40     trace_log: list[dict]
```

- This defines **the full state** that flows between nodes in the graph.
- Every Node reads and writes in this state.

### 1.3 Config dataclasses

```python
43 @dataclass
44 class RouterConfig:
45     use_heuristics: bool = True

49 @dataclass
50 class CopilotConfig:
51     max_repairs: int = 2
52     router: RouterConfig = field(default_factory=RouterConfig)
```

- `RouterConfig`: toggle simple heuristics on top of the LLM router.
- `CopilotConfig`: general config (how many repair tries, router config).


### 1.4 `RetailAnalyticsCopilot` class

This is the main class used by the CLI.

```python
56 class RetailAnalyticsCopilot:
57     def __init__(self, db_path: str, docs_dir: str, model_name: str, config: Optional[CopilotConfig] = None):
58         self.db_path = db_path
59         self.docs_dir = docs_dir
60         self.model_name = model_name
61         self.config = config or CopilotConfig()
62         self.max_repairs = self.config.max_repairs

64         self.db_tool = SQLiteTool(db_path)
65         self.retriever = TFIDFRetriever(docs_dir)

67         configure_dspy(model_name=model_name)
68         self.router_module = RouterModule()
69         self.nl2sql_module = NL2SQLModule()
70         self.sql_repair_module = SQLRepairModule()
71         self.synthesizer_module = SynthesizerModule()
72         self.constraint_extractor_module = ConstraintExtractorModule()

74         self.graph = self._build_graph()
```

- Lines 57–62: store paths/model/config, and set `max_repairs`.
- Line 64: create `SQLiteTool` to talk to the DB.
- Line 65: create `TFIDFRetriever` over `docs/`.
- Lines 67–72: configure DSPy and initialise all LLM modules.
- Line 74: build the LangGraph workflow once and reuse it.


### 1.5 `_build_graph` – wiring the nodes

```python
78 def _build_graph(self):
79     workflow = StateGraph(AgentState)

81     workflow.add_node("router", self._router_node)
82     workflow.add_node("retriever", self._retriever_node)
83     workflow.add_node("planner", self._planner_node)
84     workflow.add_node("nl2sql", self._nl2sql_node)
85     workflow.add_node("executor", self._executor_node)
86     workflow.add_node("validator", self._validator_node)
87     workflow.add_node("repair", self._repair_node)
88     workflow.add_node("synthesizer", self._synthesizer_node)
```

- Creates a `StateGraph` with all the nodes of the pipeline.

Then edges:

```python
92  workflow.set_entry_point("router")

94  workflow.add_conditional_edges(
95      "router",
96      self._route_after_router,
97      {"retriever": "retriever", "nl2sql": "nl2sql"},
98  )

113 workflow.add_conditional_edges(
114     "retriever",
115     self._route_after_retriever,
116     {"planner": "planner", "synthesizer": "synthesizer"},
117 )

122 workflow.add_edge("planner", "nl2sql")
123 workflow.add_edge("nl2sql", "executor")
124 workflow.add_edge("executor", "validator")

126 workflow.add_conditional_edges(
127     "validator",
128     self._route_after_validator,
129     {"synthesizer": "synthesizer", "repair": "repair"},
130 )

135 workflow.add_edge("repair", "nl2sql")
136 workflow.add_edge("synthesizer", END)
```

- After **router**: either go to `retriever` or directly to `nl2sql`.
- After **retriever**: either go to `planner` (hybrid) or straight to `synthesizer` (pure RAG).
- After **executor**: go to **validator**.
- After **validator**: either finish (`synthesizer`) or try **repair** and then back to `nl2sql`.
- Finally, `synthesizer` leads to `END`.

Helper functions like `_route_after_router`, `_route_after_retriever`, `_route_after_validator`
decide which edge to follow based on the state (route, SQL error, repair_count, etc.).


### 1.6 Router node (`_router_node`)

```python
166 def _router_node(self, state: AgentState) -> dict:
167     question = state["question"]
168     format_hint = state["format_hint"]
170     self._log(state, "router", f"Routing question: {question[:50]}...")
```

- Reads the question + format hint.
- Logs a short message.

```python
172     try:
173         result = self.router_module(question=question, format_hint=format_hint)
174         route = result.route if hasattr(result, "route") else "hybrid"
175         reasoning = result.reasoning if hasattr(result, "reasoning") else ""
176     except Exception as e:
177         self._log(state, "router", f"Router error: {e}")
178         route = "hybrid"
179         reasoning = ""
```

- Calls the DSPy `RouterModule` to decide `rag` / `sql` / `hybrid`.
- If anything fails, fallback to `"hybrid"`.

After that, the code applies **simple heuristics** on the question text to override the route
when it’s clearly a policy-only or clearly numeric SQL question
(keywords like `"return policy"`, `"how many"`, `"revenue"`, `"top 3"`, etc.).

Finally, it returns:

```python
return {
    "route": route,
    "reasoning": reasoning,
}
```

So the state now contains which path to follow.


### 1.7 Retriever node (`_retriever_node`)

```python
262 def _retriever_node(self, state: AgentState) -> dict:
263     question = state["question"]
264     self._log(state, "retriever", "Retrieving documents...")
266     chunks = self.retriever.retrieve(question, top_k=5)
```

- Uses `TFIDFRetriever` to get top‑5 chunks from `docs/`.

It then converts `Chunk` objects → dicts, saves scores,
and returns:

```python
return {
    "retrieved_chunks": [
        {"id": c.id, "content": c.content, "source": c.source, "score": c.score}
        for c in chunks
    ],
    "retrieval_scores": [c.score for c in chunks],
}
```


### 1.8 Planner node (`_planner_node`)

- Reads `retrieved_chunks`.
- Calls `ConstraintExtractorModule` (DSPy) with:
  - the question,
  - the retrieved text.
- Extracts:
  - campaigns (e.g. “Summer Beverages 1997” → date range),
  - KPI types (AOV / margin),
  - any filters.
- Stores a summarized `constraints` dict in the state
  (dates, categories, KPI name, etc.).


### 1.9 NL2SQL node (`_nl2sql_node`)

- Computes a **schema string** from the DB using `SQLiteTool.get_schema()`.
- Calls the `NL2SQLModule` with:
  - question,
  - schema,
  - constraints,
  - format_hint.
- Saves the raw SQL string into `state["sql_query"]`.
- Logs the first ~120 chars of the SQL for debugging.


### 1.10 Executor node (`_executor_node`)

- Reads `sql_query` from the state.
- If it is empty, returns a `sql_result` with an error `"No SQL query provided"`.
- Otherwise:
  - calls `self.db_tool.execute_query(sql)`,
  - builds a dict with `columns`, `rows`, `error`, `tables_used`,
  - puts that in `state["sql_result"]`,
  - logs how many rows and whether there was an error.


### 1.11 Validator + Repair nodes

**Validator (`_validator_node`)**:

- If `sql_result["error"]` is set:
  - logs that there is an error and lets `_route_after_validator` decide to go to `repair`.
- If there is no error:
  - logs the row count and sends control to the synthesizer.

**Repair (`_repair_node`)**:

- Reads the current `sql_query`, `sql_result["error"]`, constraints, and schema.
- Calls `SQLRepairModule` (DSPy) to propose a new SQL query.
- Increments `repair_count`.
- If repair fails, it just increases `repair_count` and keeps the old SQL.


### 1.12 Synthesizer node (`_synthesizer_node`)

This is where the **final answer** is assembled.

Key steps:

1. Build `retrieved_context` from RAG chunks (or `"No documents retrieved."`).
2. Turn `sql_result` rows/columns into a small JSON string (`sql_result_str`) for the LLM.
3. Extract:
   - numeric scalar from SQL (`_extract_scalar_from_sql`),
   - numeric scalar from docs (`_extract_scalar_from_text`) for pure RAG,
   - structured dict/list from SQL (`_build_structured_from_sql`).
4. Call `self.synthesizer_module(...)` to get:
   - `final_answer` proposal in text,
   - `explanation`,
   - base `confidence`.
5. **Override** the LLM answer when we have stronger evidence:
   - use structured result from SQL when format is dict/list,
   - use scalar from SQL for int/float answers,
   - use scalar from docs for RAG-only numeric answers.
6. Build:
   - `citations` (`_build_citations`),
   - final numeric `confidence` (`_calculate_confidence` combining route, scores, base_confidence).
7. Log and return `{"final_answer": ..., "explanation": ..., "confidence": ..., "citations": ...}`.


### 1.13 Helper methods

- `_extract_scalar_from_sql`  
  Looks at SQL rows and picks a single number when `format_hint` is `int` or `float`.
- `_extract_scalar_from_text`  
  Uses regex to grab first number from text for policy docs.
- `_build_structured_from_sql`  
  For questions that expect e.g. `list[{product:str, revenue:float}]`
  it maps SQL rows into dictionaries with correct keys.
- `_parse_answer` + `_extract_dict`  
  Parses LLM textual answers into Python types using `format_hint`.
- `_calculate_confidence`  
  Combines:
  - route (`rag` / `sql` / `hybrid`),
  - presence of errors,
  - retrieval scores,
  - base LLM confidence,
  into a single float between 0 and 1.
- `_build_citations`  
  Wraps DB tables used + doc sources into a simple citations list.
- `_log`  
  Appends structured trace events into `trace_log` (node name, message, timestamp).

### 1.14 `run` method

```python
def run(self, question: str, format_hint: str) -> dict:
    initial_state = {
        "question": question,
        "format_hint": format_hint,
        "route": "hybrid",
        "reasoning": "",
        "retrieved_chunks": [],
        "retrieval_scores": [],
        "constraints": {},
        "sql_query": "",
        "sql_result": {},
        "sql_explanation": "",
        "repair_count": 0,
        "max_repairs": self.max_repairs,
        "final_answer": None,
        "explanation": "",
        "confidence": 0.0,
        "citations": [],
        "trace_log": [],
    }

    final_state = self.graph.invoke(initial_state)
    return {
        "final_answer": final_state.get("final_answer"),
        "sql": final_state.get("sql_query", ""),
        "confidence": final_state.get("confidence", 0.0),
        "explanation": final_state.get("explanation", ""),
        "citations": final_state.get("citations", []),
        "trace": final_state.get("trace_log", []),
    }
```

- Prepares the initial `AgentState`.
- Runs the LangGraph state machine.
- Returns a clean dict used by the CLI.


## 2. `dspy_signatures.py` – LLM Modules & Signatures (DSPy)

This file is the **LLM interface**:
- Defines signatures (input/output format),
- Builds Modules that use `dspy.ChainOfThought`,
- Configures DSPy on the local Ollama model.

### 2.1 Signatures

- `RouterSignature`  
  - Inputs:
    - `question: str`
    - `format_hint: str`
  - Outputs:
    - `route: Literal["rag", "sql", "hybrid"]`
    - `reasoning: str`
  - Description explains when to use each route.

- `NL2SQLSignature`  
  - Inputs: `question`, `schema`, `constraints`, `format_hint`.
  - Outputs: `sql_query`, `reasoning`.

- `SQLRepairSignature`  
  - Inputs: `question`, `schema`, `failed_sql`, `error`, `constraints`.
  - Output: `repaired_sql`.

- `SynthesizerSignature`  
  - Inputs: `question`, `format_hint`, `retrieved_context`, `sql_result`, `sql_query`.
  - Outputs: `final_answer`, `explanation`, `confidence`.

- `ConstraintExtractorSignature`  
  - Inputs: `question`, `retrieved_chunks`.
  - Outputs: structured fields (campaign name, date range, KPI, etc. – according to your definition).


### 2.2 Modules

Each module is a thin wrapper around one signature:

- `RouterModule(dspy.Module)`  
  - `__init__`: creates `self.router = dspy.ChainOfThought(RouterSignature)`.
  - `forward(question, format_hint)`: calls that chain and returns `dspy.Prediction`.

- `NL2SQLModule`  
  - `__init__`: `self.nl2sql = dspy.ChainOfThought(NL2SQLSignature)`.
  - `forward(question, schema, constraints, format_hint)`.

- `SQLRepairModule`  
  - `__init__`: `self.repair = dspy.ChainOfThought(SQLRepairSignature)`.
  - `forward(question, schema, failed_sql, error, constraints)`.

- `SynthesizerModule`  
  - `__init__`: `self.synthesizer = dspy.ChainOfThought(SynthesizerSignature)`.
  - `forward(question, format_hint, retrieved_context, sql_result, sql_query)`.

- `ConstraintExtractorModule`  
  - `__init__`: `self.extractor = dspy.ChainOfThought(ConstraintExtractorSignature)`.
  - `forward(question, retrieved_chunks)`.


### 2.3 DSPy configuration (`configure_dspy`)

```python
def configure_dspy(model_name: str = "phi3.5:3.8b-mini-instruct-q4_K_M"):
    lm = dspy.LM(
        model=f"ollama_chat/{model_name}",
        api_base="http://localhost:11434",
        api_key="",
        temperature=0.1,
        max_tokens=512,
    )
    dspy.configure(lm=lm)
```

- Sets DSPy to use **Ollama chat endpoint** for the given model name.
- Low temperature (0.1) to make outputs more deterministic.


### 2.4 Training examples helpers

- `get_router_training_examples()`  
  Returns a list of `dspy.Example` instances labelled with:
  - `question`, `format_hint`, and correct `route`.

- `get_nl2sql_training_examples()`  
  Returns supervised examples for mapping question + schema + constraints → SQL.

These functions are used by the optimizer script (e.g. `optimize_router.py`) to show **DSPy impact**.


## 3. `tools/sqlite_tool.py` – Database access

This file isolates all interaction with SQLite.

### 3.1 `QueryResult` dataclass

- Fields:
  - `columns: list[str]`
  - `rows: list[tuple]`
  - `error: Optional[str] = None`
  - `tables_used: list[str] = None`
- `__post_init__`:
  - Ensures `tables_used` is always a list (never `None`).
- Properties:
  - `success` – returns `True` if `error is None`.
  - `row_count` – `len(self.rows)`.
- `to_dict_list` – converts rows/columns → list of dicts, handy for JSON logging.


### 3.2 `SQLiteTool` class

- `__init__(db_path)`:
  - Stores `self.db_path = Path(db_path)`.
  - Raises `FileNotFoundError` if DB path doesn’t exist.
- `_get_connection()`:
  - Opens a SQLite connection.
  - Uses `row_factory = sqlite3.Row` so rows can be accessed by column name.
- `get_schema()`:
  - Queries `sqlite_master` for table names.
  - Runs `PRAGMA table_info("<table>")` for each table.
  - Builds a human-readable schema string like:
    `Orders(OrderID(INTEGER), OrderDate(TEXT), ...)`.
  - This schema is passed to LLM in `NL2SQL`.
- `execute_query(sql: str) -> QueryResult`:
  - Opens a connection, executes the query.
  - Captures:
    - `columns` from `cursor.description`,
    - `rows` from `cursor.fetchall()`,
    - and any exception as `error`.
  - Automatically closes the connection in a `finally` block.


## 4. How this folder fits with `run_agent_hybrid.py`

At the project root there is a CLI:

```python
from agent.graph_hybrid import RetailAnalyticsCopilot
```

- It parses CLI arguments (DB path, docs dir, model name, batch of questions).
- For each question, it calls:

  ```python
  result = copilot.run(question=text, format_hint=format_hint)
  ```

- Then prints `final_answer`, `confidence`, and a summary table.

So the **agent layer** (`graph_hybrid.py`, `dspy_signatures.py`, `sqlite_tool.py`) is completely separated from:
- the CLI,
- the data folder,
- and the RAG folder that only does retrieval.

