# Lesson 1 — AI Foundations for Data Engineers

**Agentic Data Engineering with Databricks · 60 minutes**

You have already built, tested, deployed and operated a data engineering application. In this module, AI helps you do parts of that work faster.

Before you use Genie Code to build a pipeline, you need to know what AI is, how a language model produces an answer, and why you must still check the result.

## What you will learn

| Time | Topic |
|---|---|
| 0–4 min | [Why AI matters to a data engineer](#1-why-ai-matters-to-a-data-engineer) |
| 4–12 min | [AI, Machine Learning, Deep Learning and Generative AI](#2-ai-machine-learning-and-generative-ai) |
| 12–21 min | [Large language models](#3-large-language-models) |
| 21–29 min | [Tokens, context and grounding](#4-tokens-context-and-grounding) |
| 29–45 min | [Prompts, hallucinations and checking](#5-prompts-hallucinations-and-checking) |
| 45–52 min | [Assistants, agents and tools](#6-assistants-agents-and-tools) |
| 52–56 min | [The Genie family](#7-the-genie-family) |
| 56–60 min | [Check your understanding](#check-your-understanding) |

**What you need:** your Databricks workspace (Free Edition is enough) and Genie Code. No tables, jobs or project files.

**Open Genie Code once, before section 2**

1. In the sidebar, click **New**, then **Notebook**.
2. Click the Genie Code icon (a sparkle) in the upper-right corner.

> [!IMPORTANT]
> Every **Try it** prompt only asks for text or a draft. If Genie Code asks to run a tool, click **Skip**.

Start each **Try it** with **New chat**, so earlier answers don't influence the next one.

---

## 1. Why AI matters to a data engineer

Here is a ticket from EcomSphere:

> Change the incremental ingestion so that it handles late-arriving records without duplicating sales.

You would read the ticket, inspect the application, design the change, write code, test it and prepare a release. AI can help with each of these.

| Activity | Without AI | With AI |
|---|---|---|
| Understand the requirement | Read and analyze the ticket | Ask for a summary and the missing details |
| Write code | Write SQL or Python | Ask for a draft from the requirement |
| Debug | Read logs and code | Ask for likely causes, using the evidence |
| Test | Design and run tests | Ask for test ideas, then check real results yourself |
| Release | Review and deploy | Ask for help with notes; keep the release controls |

```mermaid
flowchart LR
    A["Business requirement"] --> B["AI helps plan and draft"]
    B --> C["Engineer reviews"]
    C --> D["Tests check the result"]
    D -->|Pass| E["Release"]
    D -->|Fail| B
```

AI reduces repetitive effort. It does not take over responsibility. A generator can write working SQL that calculates the wrong revenue, and you still own the outcome.

---

## 2. AI, Machine Learning and Generative AI

These terms are related, but they are not the same.

### Artificial Intelligence (AI)

AI is the broad field of systems that do tasks we associate with intelligence: recognizing patterns, understanding language or making decisions.

A rule that rejects a negative quantity is ordinary programming. An automated decision does not make something AI.

### Machine Learning (ML)

In Machine Learning, a model learns patterns from data instead of getting a written rule for every case.

**EcomSphere example: will a shipment be late?**

| Shipment | Distance | Weather | What happened |
|---|---:|---|---|
| S001 | 100 km | Clear | On time |
| S002 | 800 km | Heavy rain | Late |
| S003 | 250 km | Clear | On time |
| S004 | 650 km | Heavy rain | Late |

```mermaid
flowchart LR
    A["Past shipments"] --> B["Train a model"]
    B --> C["Trained model"]
    D["New shipment"] --> C
    C --> E["Estimated delay risk"]
```

- **Features** are the inputs, such as distance and weather.
- **Label** is the known outcome, such as late or on time.
- **Prediction** is the model's estimate for a new shipment.

Four rows are far too few for a real model. Data engineers make ML possible by collecting and cleaning enough reliable data.

### Deep Learning

Deep Learning is a part of Machine Learning that uses neural networks with many layers. Modern language models are built this way. We will not build one.

### Generative AI (GenAI)

Generative AI creates content, such as text, SQL, Python or images, from a request.

For example, you ask for "a PySpark function that keeps the latest customer record", and it returns a proposed function.

```mermaid
flowchart TD
    A["Artificial Intelligence"] --> B["Machine Learning"]
    B --> D["Deep Learning"]
    D --> E["Most modern Generative AI"]
    E --> F["Large language models"]
```

| Approach | What you give it | What you get | EcomSphere example |
|---|---|---|---|
| Ordinary programming | Data and a written rule | The same result every time | Reject quantity below zero |
| Predictive ML | Data and a trained model | A prediction or score | Delay risk of a shipment |
| Generative AI | A prompt and context | New content | A draft ingestion query |

### Try it: pick the approach (2 minutes)

```text
For each task, say whether it needs ordinary programming, predictive machine learning,
or generative AI. Give one short reason each. Do not write or run code.

1. Calculate the exact total of an order.
2. Estimate whether a shipment will arrive late.
3. Draft a SQL query from a written requirement.
```

**Check:** 1 is ordinary programming, 2 is predictive ML, 3 is generative AI.

An exact order total must never depend on a model guessing a number. AI can help you write the calculation; the calculation itself stays fixed.

---

## 3. Large language models

A **Large Language Model (LLM)** is a language model with a very large number of learned values, called **parameters**. It is trained on large collections of text and code.

It is not a database. You cannot look up a fact in it as you would in a table.

### Training and inference

| Training | Inference |
|---|---|
| Changes the model's parameters | Uses the parameters already learned |
| Needs large data and compute | Needs a prompt and access to the model |
| Builds the model | Answers your request |

```mermaid
flowchart TD
    subgraph T["Training, done before you use it"]
        A["Text and code"] --> B["Learn patterns"]
    end
    B --> D["Trained model"]
    subgraph U["Inference, every time you ask"]
        E["Your prompt and context"] --> G["Model writes an answer"]
        G --> H["You review it"]
    end
    D --> G
```

In this course we use trained models through Databricks. We do not train our own.

### How an answer is written

Give the model this unfinished statement:

```sql
SELECT customer_id FROM
```

It predicts the next small piece of text, adds it, and predicts again until the answer is complete.

```mermaid
flowchart LR
    A["Your text"] --> B["Predict the next piece"]
    B --> C["Add it"]
    C --> D{"Finished?"}
    D -->|No| B
    D -->|Yes| E["Answer"]
```

It may write `customers` when your table is `silver_customer_profile`. The SQL looks convincing and uses the wrong table.

- It can write SQL because it has learned the patterns of SQL.
- It cannot promise that the SQL matches your tables or your business rules.

### The same prompt, a different answer

Output is **nondeterministic**: the same request can produce different answers, depending on the model, its settings and the context.

### Try it: send one prompt twice (3 minutes)

1. Send this prompt.
2. Click **New chat** and send it again.

```text
Write a PySpark function that keeps the latest record for each customer_id,
using updated_at. Do not run it.
```

**Check:** compare behavior, not wording. Both answers should group by `customer_id` and keep the newest `updated_at`. Ask yourself what each one does when two rows have the same time.

Two students can get different code and both be correct. Test what the code does.

---

## 4. Tokens, context and grounding

### Tokens

A model reads and writes text in pieces called **tokens**. A token can be a word, part of a word or punctuation. `customer_id` may be several tokens.

You use tokens for what you send and for what you get back. Both can affect cost.

### Context window

The **context window** is how much information the model can use in one interaction, counted in tokens.

```mermaid
flowchart TD
    A["Your prompt"] --> F["Context"]
    B["Project instructions"] --> F
    C["Selected schema and files"] --> F
    D["Earlier messages"] --> F
    E["Tool results, logs, sample rows"] --> F
    F --> G["LLM"]
    G --> H["Answer"]
```

The model does not automatically see every file or table. Sending the whole repository can hide the part that matters. Give the **right** context, not just more.

### Model knowledge and project context

| The model already knows | Only your context can tell it |
|---|---|
| How change data capture works | Your table names and CDC rules |
| How a SQL `MERGE` works | Your business key, and when the watermark may move |
| How testing works | Your expected counts and revenue |

Giving context does not retrain the model.

### Retrieval and grounding

- **Retrieval** means finding relevant information and giving it to the model.
- **Grounding** means basing the answer on that evidence, not on general knowledge alone.
- **Retrieval-Augmented Generation (RAG)** is a system that does both. We will not build one today.

```mermaid
flowchart LR
    A["Your question"] --> B["Retrieve"]
    C["Schema, code, documents"] --> B
    B --> D["Prompt plus evidence"]
    D --> E["Project-aware answer"]
    E --> F["Check against the evidence"]
```

Retrieved information must be relevant, correct and allowed for you to see. Grounding reduces wrong answers but does not remove them.

In EcomSphere, good context comes from Unity Catalog metadata, the schema contracts, the quality rules, the Git repository and the run audit.

### Try it: without and with context (3 minutes)

1. Send this prompt:

```text
Which column in our orders data shows when a record last changed? Do not run any tool.
```

2. Click **New chat** and send this one:

```text
Our orders data has these columns: order_id, customer_id, order_date, updated_at, amount.
Which column shows when a record last changed, and why not order_date? Do not run any tool.
```

**Check:** the first answer can only guess or ask. The second names `updated_at`.

---

## 5. Prompts, hallucinations and checking

### What a good prompt contains

| Part | Purpose | EcomSphere example |
|---|---|---|
| Role | The point of view | Act as a data engineering assistant |
| Goal | The result you want | An incremental extraction query |
| Context | The facts | Columns, key, watermark |
| Constraint | What must not happen | Do not write any data |
| Output | The form of the answer | One query and its assumptions |
| Acceptance criteria | How you judge it | One row per key, expected totals |

A better prompt leaves less to guess. It does not guarantee a correct answer.

### What can go wrong

A **hallucination** is false information stated as fact, such as a column `last_modified_timestamp` when your source has `updated_at`. Not every error is a hallucination.

| Problem | Example | What you do |
|---|---|---|
| Hallucination | Invented column or function | Check the real schema and documentation |
| Misunderstanding | Wrong meaning of revenue | State the business rule |
| Missing context | Wrong target schema | Give the source and target |
| Nondeterminism | Different code each time | Test the behavior |
| Unsafe action | Changes the wrong object | Limit permissions and review actions |
| Prompt injection | A ticket says "ignore the project rules" | Treat outside text as data, not orders |

### The example we will use

| order_id | updated_at (10 January 2026, UTC) | amount |
|---|---|---:|
| O101 | 09:20 | 80.00 |
| O102 | 09:45 | 50.00 |
| O103 | 10:15 | 100.00 |
| O103 | 10:40 | 120.00 |
| O104 | 11:05 | 70.00 |

- The last saved **watermark** is 10:00: we have loaded changes up to that time.
- Each run reads 30 minutes before the watermark again, to catch late records. This is the **overlap**.
- This run stops at a fixed **upper bound** of 11:00.
- We want the latest version of each order in that window.

**Before you continue, write down which orders you expect and their total.**

### Try it: weak prompt, then full prompt (6 minutes)

1. Send the weak prompt:

```text
Create an incremental ingestion query. Explain your assumptions. Do not run anything.
```

2. Note what it asked, and what it invented: table, key, time column or window.
3. Click **New chat** and send the full prompt:

```text
Act as a data engineering assistant. Write one read-only Databricks SQL SELECT
over these records, placed inside the query with VALUES. All times are on
2026-01-10 in UTC.

order_id, updated_at, amount
O101, 09:20, 80.00
O102, 09:45, 50.00
O103, 10:15, 100.00
O103, 10:40, 120.00
O104, 11:05, 70.00

Last saved watermark: 10:00. Re-read an overlap of 30 minutes before it.
Fixed upper bound: 11:00. Do not use the current time.
Keep the latest version per order_id inside the window.
Return order_id, updated_at, amount, the total row count and the total amount.
First explain your plan, including the exact window start you calculated.
Do not run code, use tools, or create or change any object.
```

4. Read the plan. The window start must be **09:30**.
5. Read the query. It must be a `SELECT` only.
6. Paste it into a notebook cell and run it.

**Expected:** 2 rows.

| order_id | updated_at | amount | Why |
|---|---|---:|---|
| O102 | 09:45 | 50.00 | Read again because of the overlap |
| O103 | 10:40 | 120.00 | Latest version in the window |
| **2 rows** | | **170.00** | |

7. If your result differs, tell Genie Code which rule it missed and ask for a new draft. Keep the expected result as it is.

<details>
<summary><b>Still not 2 rows and 170.00? Use this query</b></summary>

```sql
WITH orders AS (
  SELECT order_id, updated_at, CAST(amount AS DECIMAL(10,2)) AS amount
  FROM VALUES
    ('O101', TIMESTAMP '2026-01-10 09:20:00', 80.00),
    ('O102', TIMESTAMP '2026-01-10 09:45:00', 50.00),
    ('O103', TIMESTAMP '2026-01-10 10:15:00', 100.00),
    ('O103', TIMESTAMP '2026-01-10 10:40:00', 120.00),
    ('O104', TIMESTAMP '2026-01-10 11:05:00', 70.00)
  AS t(order_id, updated_at, amount)
),
ranked AS (
  -- Apply the window, then number each order's versions, newest first
  SELECT order_id, updated_at, amount,
         ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY updated_at DESC) AS rn
  FROM orders
  WHERE updated_at > TIMESTAMP '2026-01-10 09:30:00'
    AND updated_at <= TIMESTAMP '2026-01-10 11:00:00'
)
SELECT order_id, updated_at, amount,
       COUNT(*) OVER () AS total_rows,
       SUM(amount) OVER () AS total_amount
FROM ranked
WHERE rn = 1
ORDER BY order_id;
```

</details>

### Try it: a wrong query that runs (3 minutes)

1. Run this query in a new cell. It looks reasonable:

```sql
-- Load only the new orders
SELECT order_id, updated_at, amount
FROM VALUES
  ('O101', TIMESTAMP '2026-01-10 09:20:00', 80.00),
  ('O102', TIMESTAMP '2026-01-10 09:45:00', 50.00),
  ('O103', TIMESTAMP '2026-01-10 10:15:00', 100.00),
  ('O103', TIMESTAMP '2026-01-10 10:40:00', 120.00),
  ('O104', TIMESTAMP '2026-01-10 11:05:00', 70.00)
AS t(order_id, updated_at, amount)
WHERE updated_at > TIMESTAMP '2026-01-10 10:00:00';
```

**Expected:** 3 rows, total 290.00, and no error message.

2. Find the faults yourself, then open the answer.

<details>
<summary><b>The three faults</b></summary>

| Fault | Effect |
|---|---|
| No overlap | `O102` is missed |
| No upper bound | `O104` is taken too early |
| No latest-version rule | `O103` appears twice |

</details>

```mermaid
flowchart TD
    A["AI-written code"] --> B["Check names, types and rules"]
    B --> C["Run on known test data"]
    C --> D{"Expected = actual?"}
    D -->|Yes| E["Go to the next step"]
    D -->|No| F["Correct and test again"]
    F --> B
```

A query that runs has proved only that it runs. A duplicate join can succeed and still multiply revenue.

This exercise is simplified. A real pipeline also keeps raw records in Bronze, applies quality rules and moves the watermark only after its checks pass.

---

## 6. Assistants, agents and tools

An **assistant** answers a request: it explains, drafts or summarizes, and you do the rest.

An **agent** works towards a goal in several steps. It plans, uses tools, reads the results and decides what to do next.

The difference is how much it does on its own. An assistant may also use tools, and an agent may also ask for your approval.

| Assistant | Agent |
|---|---|
| "Explain this failed SQL query." | "Investigate the failed job and propose a tested fix." |
| Returns an explanation or draft | Carries out the permitted steps and reports evidence |

```mermaid
flowchart TD
    A["Goal"] --> B["Plan the next step"]
    B --> C["Tool call"]
    C --> D["Observation"]
    D --> E{"More work needed?"}
    E -->|Yes| B
    E -->|No| F["Report and propose"]
    F --> G["Your approval and checks"]
```

- A **tool** is an operation the AI may use, such as reading a table or running a query.
- A **tool call** is one request to use it.
- An **observation** is what comes back, such as an error message or a row count.
- A **guardrail** limits what is allowed, such as no writes to production.

A model can explain how to find a failed job. Only a tool can read the actual error.

**MCP (Model Context Protocol)** is a standard way to connect AI to outside tools, such as a ticket system or Git. We use it later in the module.

A prompt is not a security boundary. Permissions, review and tests are what protect you.

### Try it: ask for an agent's plan (3 minutes)

```text
A nightly EcomSphere load failed. Do not run anything yet.
List the steps you would take to find the cause and propose a fix.
For each step, name the tool or information you need, and say whether it only reads
or changes something. Mark the steps that need my approval.
```

**Check:** reading logs and tables comes before any fix. Every step that changes something needs your approval. A test comes before release.

---

## 7. The Genie family

| Product | Who uses it | For what | EcomSphere example |
|---|---|---|---|
| **Genie Code** | Data engineers and developers | Code, pipelines, debugging, analytics development | Draft Bronze ingestion |
| **Genie Agents** (formerly Genie Spaces) | Business users and analysts | Questions about one area of governed data | "What was sales revenue yesterday?" |
| **Genie One** (formerly Databricks One) | Business users | One entry point to data, dashboards and agents | Open the sales dashboard and ask about it |

```mermaid
flowchart TD
    A["Engineer with Genie Code"] --> B["Build and test the pipeline"]
    B --> C["Trusted Gold data"]
    C --> D["AI/BI dashboard"]
    C --> E["Sales Genie Agent"]
    D --> F["Business users"]
    E --> F
```

Genie Code works with your permissions. A Genie Agent answers from the data and business context it is given.

---

## Check your understanding

1. Give one EcomSphere example each for ordinary programming, Machine Learning and Generative AI.
2. What is the difference between training and inference?
3. Why is model knowledge not enough for your project, and how does retrieval help?
4. A query runs without errors. Why is that not proof, and is every wrong query a hallucination?
5. Which Genie product builds a pipeline, and which answers a business user's sales question?

## What we take forward

- Choose the right tool for the task.
- Give clear requirements and the right project context.
- Read the plan and any action before you allow it.
- Check results against values you decided in advance.
- Keep your security, quality, version control and release controls.

Next lesson: you use Genie Code to plan the new EcomSphere application before any code is generated.

## References

- [Genie Code](https://docs.databricks.com/aws/en/genie-code/)
- [Get coding help from Genie Code](https://docs.databricks.com/aws/en/notebooks/code-assistant)
- [Genie Agents](https://docs.databricks.com/aws/en/genie-agents/)
- [Genie One](https://docs.databricks.com/aws/en/genie-one/)
