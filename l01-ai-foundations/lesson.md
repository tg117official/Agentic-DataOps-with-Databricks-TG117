# Lesson 1 — AI Foundations and Databricks Genie

**Agentic Data Engineering with Databricks | 60 minutes**

> How can AI help a data engineer write code, understand business requirements, investigate failures and work with actual business data?

## Learning path

| Time | Concepts |
|---|---|
| 0–5 min | [Artificial Intelligence, Machine Learning and Generative AI](#1-artificial-intelligence-machine-learning-and-generative-ai) |
| 5–15 min | [LLMs, training, inference and tokens](#2-large-language-models-llms) |
| 15–25 min | [Prompt, context, context window and grounding](#3-prompts-context-and-grounding) |
| 25–32 min | [Hallucination, nondeterminism and verification](#4-hallucination-nondeterminism-and-verification) |
| 32–40 min | [AI assistants, agents, planning and tools](#5-ai-assistants-ai-agents-and-tools) |
| 40–45 min | [Business context and data access](#6-business-context-and-data-access) |
| 45–57 min | [Databricks Genie family and Genie Code](#7-databricks-genie) |
| 57–60 min | [Knowledge assessment](#8-check-your-understanding) |

**What you need**

- ChatGPT, Gemini or Claude for the first part. Choose one.
- A Databricks learning workspace with Genie Code and available compute for the final activity.
- One small synthetic orders table. Prepare it before the lesson using the [setup in section 7.2](#72-prepare-the-sample-table).
- No EcomSphere repository or previous project is required.

Use only the synthetic data in this lesson. Use a fresh chat when comparing prompts, and do not send company data, credentials, real job logs or private code to an unapproved AI service.

---

## 1. Artificial Intelligence, Machine Learning and Generative AI

### The concepts

| Concept | What is it? | Why use it? |
|---|---|---|
| **Artificial Intelligence (AI)** | The broad field of systems that perform tasks associated with human intelligence. | Understand language, recognize patterns or support decisions. |
| **Machine Learning (ML)** | A part of AI in which a model learns patterns from data. | Predict an outcome using past observations. |
| **Deep Learning** | A type of ML using neural networks with multiple layers. | Learn more complex patterns, such as those in text or images. |
| **Generative AI (GenAI)** | AI that produces content such as text, images or code. | Generate or explain a SQL query, Python function or report. |

An ordinary program follows explicitly written rules. A predictive ML model learns patterns and estimates an outcome. Generative AI produces content based on its inputs.

```mermaid
flowchart TD
    A["Artificial Intelligence"] --> B["Machine Learning"]
    A --> C["Other AI approaches"]
    B --> D["Deep Learning"]
    D --> E["Many modern Generative AI models"]
    E --> F["Generative language models"]
    E --> G["Image and other generation models"]
```

This is a simplified view: Generative AI describes a capability, not a single architecture. Not all deep learning models generate content.

### Activity — choose the right approach

Paste this prompt into your AI chat:

```text
For each task, identify whether ordinary programming, predictive
machine learning, or generative AI is the most appropriate approach.
Give one short reason per task.

1. Calculate the total amount of completed orders.
2. Predict whether a delivery will be late using historical deliveries.
3. Write a SQL query from a description of a business requirement.

Do not execute code or use external tools.
```

**Expected observations**

| Task | Appropriate approach |
|---|---|
| Calculate the total | Ordinary programming / SQL |
| Predict delivery delay | Predictive ML |
| Draft SQL | Generative AI |

**Data engineering relevance:** AI can generate the query. Once the query is approved, SQL performs the calculation using the agreed business rule. We do not ask an LLM to guess the correct revenue.

---

## 2. Large Language Models (LLMs)

### 2.1 LLM, training and inference

- **Large Language Model (LLM):** A model trained to process language and, in modern generative LLMs, produce text or code. Examples include the language models used by ChatGPT, Gemini and Claude.
- **Training:** Learning patterns from training data by adjusting internal numerical values called parameters.
- **Inference:** Using the already-trained model to produce an answer for a new request.

```mermaid
flowchart LR
    A["Training data"] --> B["Training"]
    B --> C["Trained model"]
    D["New prompt"] --> E["Inference"]
    C --> E
    E --> F["Generated response"]
```

Giving an LLM a new prompt does not normally retrain its parameters. We are using inference.

**AI application vs model:** ChatGPT and Genie Code are applications that use AI models. Applications can add features such as chat history, file access, retrieval and tool execution. The underlying model is one part of that system.

### 2.2 Tokens and response generation

A **token** is a small unit of text processed by a language model. It may be a word, part of a word, punctuation or another fragment.

For example, `order_id` may be split into several tokens. Exact tokenization depends on the model.

- **Input tokens:** Text and other information supplied to the model.
- **Output tokens:** Text generated by the model.

Tokens matter because they determine how much text the model can process and may affect usage costs.

Modern generative LLMs commonly generate responses by predicting and adding the next token, then repeating the process.

```mermaid
flowchart LR
    A["SELECT"] --> B["Predict next token"]
    B --> C["Add token to response"]
    C --> D{"Finished?"}
    D -->|No| B
    D -->|Yes| E["Generated SQL"]
```

### Activity — explain and modify existing code

We have a small PySpark DataFrame called `orders`. The following code calculates the sum of the amount column.

```python
from pyspark.sql import functions as F

result = orders.agg(F.sum("amount").alias("total_amount"))
```

Paste the following into your AI chat:

```text
Act as a data engineering assistant.

Explain this PySpark snippet in simple English:

from pyspark.sql import functions as F
result = orders.agg(F.sum("amount").alias("total_amount"))

Then modify it to include only records where status equals "Completed".
Keep the answer short. Provide the modified code and one sentence
explaining the change. Do not run code or use tools.
```

**Expected idea**

```python
from pyspark.sql import functions as F

# Keep only completed orders, then calculate their total.
result = (
    orders.filter(F.col("status") == "Completed")
          .agg(F.sum("amount").alias("total_amount"))
)
```

Different generated implementations may also be correct.

**What did we experience?**

- The application sent our request to a trained language model.
- The model used inference to generate the explanation and code.
- The request and response were processed as tokens.
- No actual DataFrame was accessed or executed.

**Data engineering relevance:** Explain unfamiliar code and draft a small transformation. Review it before use.

---

## 3. Prompts, Context and Grounding

### The concepts

| Concept | Meaning |
|---|---|
| **Prompt** | The question or instruction supplied to AI. |
| **Context** | The relevant information available to AI when it handles a request: schema, rules, examples, code, history or retrieved evidence. |
| **Context window** | The model's limited token budget for processing an interaction, including available input context and generated output, depending on the model. |
| **Prompt engineering** | Making a request precise by providing an objective, relevant information, constraints and the desired output. |
| **Retrieval** | Finding relevant information from an available source and supplying it to the model. |
| **Grounding** | Basing the answer on supplied or retrieved evidence rather than unsupported assumptions. |

```mermaid
flowchart LR
    A["Prompt: What should AI do?"] --> C["LLM"]
    B["Context: What does it need to know?"] --> C
    C --> D["Response"]
```

A model may understand SQL but does not automatically know our actual table names, column names or business definitions. A larger context window can help, but relevant context matters more than sending every file or log.

### Activity — the same task without and with context

Open a fresh chat for each prompt.

**Prompt A — insufficient context**

```text
Write a SQL query to calculate recognized revenue from our orders.
Explain any assumptions or missing information.
Do not search, access external data, or run code.
```

The AI may ask for the schema or revenue definition, or draft a query based on assumptions. There is not enough information to determine the correct business calculation.

**Prompt B — clear context**

```text
Act as a data engineering assistant.

The fictional table orders contains three columns:
- order_id: unique order identifier
- status: order status (Completed, Cancelled, Pending)
- amount: order amount

Business rule: recognized revenue is the sum of amount for Completed
orders only. Each record represents one order.

Write one read-only SQL query to return recognized_revenue.
Use these exact column names. Explain the logic in one sentence.
Do not search, access external data, or execute code.
```

**Expected query**

```sql
SELECT SUM(amount) AS recognized_revenue
FROM orders
WHERE status = 'Completed';
```

**What improved?**

| Prompt A | Prompt B |
|---|---|
| No known schema or revenue definition | Exact table, columns and business rule |
| May require clarification | Can produce a grounded query |
| Success is not defined | Clear expected calculation and result column |

The underlying model did not need to be retrained. We supplied the relevant context.

**Data engineering relevance:** Give AI the actual schema, business requirements and desired output before asking it to write code. In later lessons, we will retrieve context from systems automatically. Retrieval-Augmented Generation (RAG) is a broader topic we will cover separately.

---

## 4. Hallucination, Nondeterminism and Verification

### The concepts

| Concept | What is it? |
|---|---|
| **Hallucination** | An unsupported or false claim presented as factual, such as asserting that our table contains a nonexistent column. |
| **Nondeterminism** | A response can vary between attempts even for the same prompt. Model settings, context and generation choices affect the result. |
| **Acceptance criteria** | The conditions a result must satisfy before we accept it. |
| **Verification** | Checking an answer against actual evidence or an independently calculated expected result. |

Not all wrong code is a hallucination. A valid query using the wrong business rule is a logic error.

### Activity — verify a business result

Use this four-row synthetic dataset. It will be the same dataset used in Databricks.

| order_id | status | amount |
|---|---|---:|
| O101 | Completed | 100 |
| O102 | Completed | 150 |
| O103 | Cancelled | 500 |
| O104 | Pending | 200 |

**Business rule:** Only completed orders contribute to recognized revenue.

| Calculation | Expected result |
|---|---:|
| Sum of all order amounts | 950 |
| Sum of completed order amounts | **250** |

Consider this query:

```sql
SELECT SUM(amount) AS recognized_revenue
FROM orders;
```

It may execute successfully, but it returns 950 instead of 250. This is a prepared example of incorrect business logic, regardless of whether the AI made a mistake in the previous activity.

Paste this prompt:

```text
Review the following read-only SQL query against the business rule.

Table orders (order_id, status, amount):
O101, Completed, 100
O102, Completed, 150
O103, Cancelled, 500
O104, Pending, 200

Business rule: recognized revenue includes Completed orders only.

Query:
SELECT SUM(amount) AS recognized_revenue FROM orders;

Calculate its actual result and the correct expected result.
Identify the mistake and provide a corrected query.
Use only the supplied data. Do not execute code or use tools.
```

**Expected observation:** The missing status filter is a logic error. The correct query returns 250.

If AI instead claims that a column called `payment_status` exists in this table, that is an unsupported claim about the schema. Verify against the supplied three column names.

If we repeat the prompts, the explanation or query structure may differ. The acceptance criteria remain unchanged.

**Data engineering relevance:** A successful job does not prove that the dataset is correct. Validate business logic, grain, counts and totals independently.

---

## 5. AI Assistants, AI Agents and Tools

### 5.1 Assistant and agent

| AI assistant | AI agent |
|---|---|
| Helps answer a request or produce a draft. | Works towards a goal through multiple steps. |
| Example: explain an error log. | Example: retrieve the log, inspect code, propose a fix and test it when authorized. |
| The engineer decides what happens next. | The system may take permitted actions and use their results to decide the next step. |

These are interaction patterns, not mutually exclusive products. An assistant may have tools, and an agent may require human approval.

### 5.2 Planning, tools and observations

| Concept | Meaning | Example |
|---|---|---|
| **Goal** | The result we want. | Diagnose a failed data pipeline. |
| **Plan** | A sequence of proposed steps. | Inspect the log, schema and code. |
| **Tool** | An available operation that the AI system can request. | Read a job log or query a table. |
| **Tool call** | A request to perform that operation. | Fetch the failed job's log. |
| **Observation** | The actual result of the tool call. | The returned error message. |
| **Human-in-the-loop** | A person reviews or approves actions where required. | Approve a proposed code change. |
| **Guardrail** | A constraint that limits actions. | No writes to production. |

```mermaid
flowchart TD
    A["Goal"] --> B["Plan a step"]
    B --> C["Request permitted tool action"]
    C --> D["Observe actual result"]
    D --> E{"Goal achieved?"}
    E -->|No| B
    E -->|Yes| F["Report result"]
```

### Activity — investigate a failed job

The following is a simplified, fictional job error.

```text
Job: daily_revenue
Task: calculate_revenue
Status: FAILED

AnalysisException: UNRESOLVED_COLUMN: order_total
Available columns: order_id, status, amount
```

**Prompt**

```text
A Databricks job named daily_revenue failed.

Task: calculate_revenue
Error: UNRESOLVED_COLUMN: order_total
Available columns: order_id, status, amount

Explain the likely cause of the failure.

Then propose a short investigation plan. For each step, state
which evidence or tool you would need, and whether that step only
reads information or changes something.

Do not access Databricks, run tools, or modify any resource.
Distinguish what you know from the supplied log from what still
needs to be verified.
```

**Expected observations**

- The error suggests the code references a column absent from the available schema.
- The likely candidate column is `amount`, but its business meaning must be confirmed.
- A reasonable investigation starts by reading the failed task and relevant code.
- A proposed fix must be reviewed and tested before deployment.

The AI has generated a **plan**. It has not retrieved the actual job run or performed an agentic investigation.

**Data engineering relevance:** AI can assist with investigation, testing and deployment preparation. Actual action requires appropriate tools, permissions and review. A prompt is not a security boundary.

---

## 6. Business Context and Data Access

**Model knowledge** and **access to business data** are different.

An LLM can know how to calculate revenue without knowing the values in our organization's actual orders table.

### Activity — ask without providing live data

Open a fresh chat in the general-purpose AI application.

```text
What is the current recognized revenue in the actual orders
table in my Databricks workspace?

I have not supplied the data or business definition in this
conversation. Do not use connected services or external tools.
Only answer if you have sufficient evidence, otherwise tell me
what information you need.
```

**Expected observation:** There is insufficient evidence to give a reliable actual revenue number.

A general-purpose AI application can work with business data if we provide it or connect authorized tools. But real enterprise data changes over time and has access rules. We need an appropriate way to retrieve the current data and relevant business context.

```mermaid
flowchart TD
    A["General language knowledge"] --> D["AI application"]
    B["Authorized business context"] --> D
    C["Permitted access to current data"] --> D
    D --> E["Evidence-based business answer"]
```

This is where a Databricks-integrated AI experience becomes useful.

---

## 7. Databricks Genie

### 7.1 The Genie family

| Experience | Purpose |
|---|---|
| **Genie Code** | AI assistance and agentic development inside Databricks: write code, inspect workspace context and investigate technical problems. |
| **Genie Agents** (formerly Genie Spaces) | Natural-language analytics over a curated business data domain. |
| **Genie One** (formerly Databricks One) | An entry point for business users to explore authorized data, dashboards and AI experiences. |
| **Genie ZeroOps** | Background AI-assisted investigation of supported operational issues and proposed fixes (Beta; workspace availability varies). |

Today we use only Genie Code. The other experiences will be covered in the relevant lessons.

### 7.2 Prepare the sample table

Use an authorized learning workspace. Open a new **Python notebook**, attach available compute, and choose an existing catalog in which you can create a schema and table.

Run the following cell once before the Databricks activity. Change the catalog and schema names to match your environment. `workspace` and `tg117_ai_l01_sp` are examples, not mandatory names.

```python
# Choose an existing catalog and a dedicated personal exercise schema.
CATALOG = "workspace"       # Replace with your actual catalog name.
SCHEMA = "tg117_ai_l01_sp"  # Choose a unique exercise schema.

schema = f"`{CATALOG}`.`{SCHEMA}`"
table = f"{schema}.`orders`"

# Create the exercise schema and the four-row Delta table if absent.
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {schema}")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {table}
USING DELTA
COMMENT 'Synthetic Lesson 1 data. Recognized revenue is the sum of amount for Completed orders only. One row per order.'
AS
SELECT order_id, status, CAST(amount AS DECIMAL(10, 2)) AS amount
FROM VALUES
  ('O101', 'Completed', 100),
  ('O102', 'Completed', 150),
  ('O103', 'Cancelled', 500),
  ('O104', 'Pending', 200)
AS v(order_id, status, amount)
""")

# Show the qualified table name and verify the inserted data.
print(f"Exercise table: {table}")
spark.sql(f"SELECT * FROM {table} ORDER BY order_id").show()
```

**Expected output**

| order_id | status | amount |
|---|---|---:|
| O101 | Completed | 100.00 |
| O102 | Completed | 150.00 |
| O103 | Cancelled | 500.00 |
| O104 | Pending | 200.00 |

The table comment contains our business definition. This is **metadata**: information describing the data. Confirm the description in Catalog Explorer before continuing.

The setup does not overwrite an existing table. If the chosen table already exists with different data or metadata, use a fresh exercise schema rather than overwriting data. If you lack CREATE SCHEMA permission, use an authorized personal schema with a newly named table.

### 7.3 Experience workspace-aware AI

Open the Genie Code pane from the upper-right corner of the notebook. In the pane's **More → Settings → Actions**, select **Ask first** if available, and check that there are no always-allow overrides for this exercise.

Start a fresh chat. Reference the exercise table with `@` if the UI provides table selection, or replace the placeholder below with the qualified table name printed by the setup.

**Prompt A — retrieve relevant context**

```text
Use only the synthetic lesson table:
<catalog>.<schema>.orders

Inspect its metadata, column names and table description.
What does recognized revenue mean for this table?
If the definition is missing, ask me instead of guessing.

Draft a single read-only SQL query to calculate recognized revenue.
Do not execute the calculation yet or modify any resource.
```

Approve only clearly identified read-only metadata actions for the exercise table. Skip unrelated actions or writes.

**Expected observations**

- Genie Code may retrieve the table metadata through its available workspace tools.
- The table description specifies the calculation.
- The proposed query must use `status = 'Completed'`.

If the table description is not automatically retrieved, ask Genie Code to inspect the metadata explicitly or paste the table description from Catalog Explorer. This still demonstrates grounding using relevant evidence; it is not proof of automatic retrieval.

**Prompt B — verify with actual data**

After reviewing the proposed SQL, send:

```text
Using only the exercise table and the business rule we just verified,
execute the reviewed read-only SELECT query if a suitable tool is
available. Return the recognized_revenue value and the SQL used.

Do not modify any table, file, notebook or job.
```

Review the proposed action. Approve only the clearly identifiable read-only SQL operation on the synthetic table.

If Genie Code only produces a draft or execution is unavailable, run the following reference query in a SQL cell yourself. Substitute the exact qualified table name.

```sql
SELECT SUM(amount) AS recognized_revenue
FROM <catalog>.<schema>.orders
WHERE status = 'Completed';
```

**Expected result**

| recognized_revenue |
|---:|
| **250.00** |

This number is the same independently verified answer from section 4. No model training was required.

If Genie Code or suitable compute is unavailable, you can still compare the metadata, prompt and reference query to understand the concept. Live retrieval and query execution remain unpractised in that case.

### 7.4 What changed?

| General-purpose AI interaction | Databricks Genie Code interaction |
|---|---|
| We supplied the example schema and rules manually. | Relevant authorized workspace metadata can be retrieved. |
| We supplied four records in the prompt. | A permitted SQL operation can query the actual exercise table. |
| The model proposed a query or calculated from supplied data. | The application can use workspace tools and report observed results. |

Both kinds of applications can use AI models and tools. Databricks Genie Code's value here is its integration with workspace context, data and permissions. It does not automatically know every business definition; the engineer must provide or validate that meaning.

---

## 8. Check your understanding

1. What is the difference between training an LLM and using inference?
2. What changed between the two revenue prompts in section 3?
3. Why is 950 an incorrect revenue result even though the SQL executes successfully? Is that necessarily a hallucination?
4. What is the difference between proposing a plan and performing an actual tool call?
5. Why did the Databricks activity need table metadata and permissions? Did we train a new model?

**Takeaway:** AI generates an answer using a model and available context. Tools can provide actual evidence and perform permitted actions. As data engineers, we remain responsible for verifying the result.

---

## Databricks references

- [Create a Delta table from a query](https://docs.databricks.com/aws/en/sql/language-manual/sql-ref-syntax-ddl-create-table-using)
- [Genie Code overview](https://docs.databricks.com/aws/en/genie-code/)
- [Navigate Genie Code and review tool actions](https://docs.databricks.com/aws/en/genie-code/navigate-genie-code)
- [Genie Agents](https://docs.databricks.com/aws/en/genie-agents/)
- [Genie One](https://docs.databricks.com/aws/en/genie-one/)
- [Genie ZeroOps](https://docs.databricks.com/aws/en/zeroops/)
