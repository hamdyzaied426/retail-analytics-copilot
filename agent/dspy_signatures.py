import dspy
from typing import Literal, List


# ============== Signatures ==============


class RouterSignature(dspy.Signature):
    """Decide whether to use RAG, SQL, or both."""

    question: str = dspy.InputField(desc="User question about retail analytics.")
    format_hint: str = dspy.InputField(desc="Expected output format (int, float, json, etc.).")

    route: Literal["rag", "sql", "hybrid"] = dspy.OutputField(
        desc="Which route to use: 'rag', 'sql', or 'hybrid'."
    )
    reasoning: str = dspy.OutputField(desc="Short explanation of the chosen route.")


class NL2SQLSignature(dspy.Signature):
    """Turn a question plus schema into a single SQLite SELECT query."""

    question: str = dspy.InputField(desc="Natural language question.")
    schema: str = dspy.InputField(desc="Compact database schema.")
    constraints: str = dspy.InputField(desc="Extra constraints like date ranges or categories.")
    format_hint: str = dspy.InputField(
        desc="Shape of the final answer (e.g. 'int', 'float', or json-like hints)."
    )

    sql: str = dspy.OutputField(
        desc="One valid SQLite SELECT query, no markdown or comments."
    )
    explanation: str = dspy.OutputField(
        desc="Brief description of what the query does."
    )


class SQLRepairSignature(dspy.Signature):
    """Fix a failing SQL query using the error and schema."""

    question: str = dspy.InputField(desc="Original question.")
    schema: str = dspy.InputField(desc="Database schema.")
    failed_sql: str = dspy.InputField(desc="The SQL that caused an error.")
    error: str = dspy.InputField(desc="Error message from SQLite.")
    constraints: str = dspy.InputField(desc="Same constraints used for NL2SQL.")

    sql: str = dspy.OutputField(
        desc="Corrected single SQLite SELECT query."
    )
    explanation: str = dspy.OutputField(
        desc="What was fixed in the SQL."
    )


class SynthesizerSignature(dspy.Signature):
    """Combine docs and SQL result into the final typed answer."""

    question: str = dspy.InputField(desc="Original user question.")
    format_hint: str = dspy.InputField(
        desc=(
            "Final answer format, for example:\n"
            "- 'int'\n"
            "- 'float'\n"
            "- '{category:str, quantity:int}'\n"
            "- 'list[{product:str, revenue:float}]'"
        )
    )
    retrieved_context: str = dspy.InputField(
        desc="Concatenated document chunks (marketing calendar, KPI definitions, etc.)."
    )
    sql_result: str = dspy.InputField(
        desc=(
            "Either JSON (columns + rows) as a string, "
            "or a short message describing an error / missing data."
        )
    )
    sql_query: str = dspy.InputField(
        desc="SQL query that was executed (for explanation only)."
    )

    final_answer: str = dspy.OutputField(
        desc="Answer that matches format_hint exactly (only the value / JSON)."
    )
    explanation: str = dspy.OutputField(
        desc="1–2 sentence explanation of how the answer was obtained."
    )
    confidence: float = dspy.OutputField(
        desc="Confidence between 0.0 and 1.0."
    )


class ConstraintExtractorSignature(dspy.Signature):
    """Pull out date ranges, categories, and KPI formulas from docs."""

    question: str = dspy.InputField(desc="User question.")
    retrieved_chunks: str = dspy.InputField(desc="Relevant text from docs.")

    date_range: str = dspy.OutputField(
        desc="Date range if found (e.g. '1997-06-01 to 1997-06-30') or 'none'."
    )
    categories: str = dspy.OutputField(
        desc="Relevant product categories or 'none'."
    )
    kpi_formula: str = dspy.OutputField(
        desc="KPI formula if found or 'none'."
    )
    other_constraints: str = dspy.OutputField(
        desc="Any other constraint text or 'none'."
    )


# ============== Modules ==============


class RouterModule(dspy.Module):
    """Route to rag / sql / hybrid."""

    def __init__(self):
        super().__init__()
        self.router = dspy.ChainOfThought(RouterSignature)

    def forward(self, question: str, format_hint: str) -> dspy.Prediction:
        return self.router(question=question, format_hint=format_hint)


class NL2SQLModule(dspy.Module):
    """Convert natural language to SQL."""

    def __init__(self):
        super().__init__()
        self.nl2sql = dspy.ChainOfThought(NL2SQLSignature)

    def forward(
        self,
        question: str,
        schema: str,
        constraints: str,
        format_hint: str,
    ) -> dspy.Prediction:
        return self.nl2sql(
            question=question,
            schema=schema,
            constraints=constraints,
            format_hint=format_hint,
        )


class SQLRepairModule(dspy.Module):
    """Repair SQL queries."""

    def __init__(self):
        super().__init__()
        self.repair = dspy.ChainOfThought(SQLRepairSignature)

    def forward(
        self,
        question: str,
        schema: str,
        failed_sql: str,
        error: str,
        constraints: str,
    ) -> dspy.Prediction:
        return self.repair(
            question=question,
            schema=schema,
            failed_sql=failed_sql,
            error=error,
            constraints=constraints,
        )


class SynthesizerModule(dspy.Module):
    """Build final answers."""

    def __init__(self):
        super().__init__()
        self.synthesizer = dspy.ChainOfThought(SynthesizerSignature)

    def forward(
        self,
        question: str,
        format_hint: str,
        retrieved_context: str,
        sql_result: str,
        sql_query: str,
    ) -> dspy.Prediction:
        return self.synthesizer(
            question=question,
            format_hint=format_hint,
            retrieved_context=retrieved_context,
            sql_result=sql_result,
            sql_query=sql_query,
        )


class ConstraintExtractorModule(dspy.Module):
    """Extract constraints from docs."""

    def __init__(self):
        super().__init__()
        self.extractor = dspy.ChainOfThought(ConstraintExtractorSignature)

    def forward(self, question: str, retrieved_chunks: str) -> dspy.Prediction:
        return self.extractor(
            question=question,
            retrieved_chunks=retrieved_chunks,
        )


# ============== DSPy Configuration (Ollama + phi3.5) ==============


def configure_dspy(model_name: str = "phi3.5:3.8b-mini-instruct-q4_K_M"):
    """Configure DSPy to talk to a local Ollama model."""
    lm = dspy.LM(
        model=f"ollama_chat/{model_name}",
        api_base="http://localhost:11434",
        api_key="",
        temperature=0.1,
        max_tokens=1024,
    )
    dspy.configure(lm=lm)
    return lm


# ============== Optional: Training Data for Optimization ==============


def get_router_training_examples() -> List[dspy.Example]:
    """Example router data for optional DSPy optimization."""
    return [
        dspy.Example(
            question="According to the product policy, what is the return window (days) for unopened Beverages?",
            format_hint="int",
            route="rag",
            reasoning="Policy question; answer is in product_policy docs.",
        ).with_inputs("question", "format_hint"),
        dspy.Example(
            question="What were the top 3 products by total revenue all-time?",
            format_hint="list[{product:str, revenue:float}]",
            route="sql",
            reasoning="Numeric question that can be answered from the database.",
        ).with_inputs("question", "format_hint"),
        dspy.Example(
            question="During 'Summer Beverages 1997', which category had the highest quantity sold?",
            format_hint="{category:str, quantity:int}",
            route="hybrid",
            reasoning="Needs date range + categories from docs and DB aggregation.",
        ).with_inputs("question", "format_hint"),
    ]


def get_nl2sql_training_examples() -> List[dspy.Example]:
    """Example NL2SQL data for optional DSPy optimization."""
    schema = (
        "Orders(OrderID, CustomerID, EmployeeID, OrderDate, ShipCountry)\n"
        'Order Details(OrderID, ProductID, UnitPrice, Quantity, Discount)\n'
        "Products(ProductID, ProductName, CategoryID)\n"
        "Categories(CategoryID, CategoryName)"
    )

    return [
        dspy.Example(
            question="Top 3 products by revenue all-time.",
            schema=schema,
            constraints="none",
            format_hint="list[{product:str, revenue:float}]",
            sql=(
                'SELECT p.ProductName AS product, '
                'ROUND(SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)), 2) AS revenue '
                'FROM "Order Details" od '
                "JOIN Orders o ON od.OrderID = o.OrderID "
                "JOIN Products p ON od.ProductID = p.ProductID "
                "GROUP BY p.ProductName "
                "ORDER BY revenue DESC "
                "LIMIT 3"
            ),
            explanation="Aggregate revenue per product, sort, and take top 3.",
        ).with_inputs("question", "schema", "constraints", "format_hint"),
        dspy.Example(
            question="Total revenue from Beverages in June 1997.",
            schema=schema,
            constraints="date_range: 1997-06-01 to 1997-06-30; categories: Beverages",
            format_hint="float",
            sql=(
                'SELECT ROUND(SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)), 2) AS revenue '
                'FROM "Order Details" od '
                "JOIN Orders o ON od.OrderID = o.OrderID "
                "JOIN Products p ON od.ProductID = p.ProductID "
                "JOIN Categories c ON p.CategoryID = c.CategoryID "
                'WHERE c.CategoryName = "Beverages" '
                'AND o.OrderDate BETWEEN "1997-06-01" AND "1997-06-30"'
            ),
            explanation="Filter by category and date, then sum revenue.",
        ).with_inputs("question", "schema", "constraints", "format_hint"),
    ]


__all__ = [
    "RouterSignature",
    "NL2SQLSignature",
    "SQLRepairSignature",
    "SynthesizerSignature",
    "ConstraintExtractorSignature",
    "RouterModule",
    "NL2SQLModule",
    "SQLRepairModule",
    "SynthesizerModule",
    "ConstraintExtractorModule",
    "configure_dspy",
    "get_router_training_examples",
    "get_nl2sql_training_examples",
]
