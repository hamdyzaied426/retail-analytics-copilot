# docs/

This folder contains the **textual knowledge base** used by the Retail Analytics Copilot.  
The RAG retriever and constraint extractor read these files to answer questions and infer constraints.

## Main Files

> File names may vary slightly, but the typical structure is:

### `product_policy.md`

- Describes **product-level policies**, for example:
  - return windows for different categories (e.g. Beverages, Dairy Products),
  - conditions for unopened / opened products,
  - special cases or exceptions.
- Used to answer **policy questions** like:
  > "What is the return window (days) for unopened Beverages?"

These questions usually go through the **RAG** route only (no SQL).

### `kpi_definitions.md`

- Contains **definitions of business KPIs**, such as:
  - Average Order Value (AOV),
  - Revenue,
  - Gross Margin,
  - possibly other metrics.
- The agent uses these definitions to:
  - know which formula to use in SQL queries,
  - explain what a KPI means in the final answer.

### `marketing_calendar.md`

- Describes **named campaigns** and their **date ranges**, for example:
  - "Summer Beverages 1997"
  - "Winter Classics 1997"
- Each campaign usually has:
  - a name,
  - a start date,
  - an end date,
  - sometimes a description.
- The agent reads this file to turn campaign names into **date filters** in SQL.

### `catalog.md`

- Describes products and categories:
  - category names (`Beverages`, `Dairy Products`, `Confections`, ...),
  - example products under each category,
  - sometimes additional notes.
- Helps the agent understand which **product categories** are relevant for each question.

## How the Agent Uses `docs/`

1. The **RAG retriever** loads and indexes these markdown files.
2. On each question, it retrieves the top-k relevant chunks.
3. The **ConstraintExtractor** reads these chunks to:
   - identify campaigns, date ranges, and KPIs,
   - derive numeric constraints where possible.
4. The **Synthesizer** uses the retrieved text to:
   - answer pure policy questions,
   - generate natural language explanations that reference the business context.

All files here are plain text/markdown so they are easy to read and modify.
