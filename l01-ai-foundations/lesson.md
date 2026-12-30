# Lesson 1 — Databricks Genie and AI Foundations

**Agentic Data Engineering with Databricks | 60 minutes**

> How does a message written in plain English become code, a query, or even a series of actions inside Databricks?

Today we will explore Genie Code first, then understand the AI concepts behind it through small examples. We do not need to build a data pipeline or use an existing project.

## Today's learning path

| Time | Topic |
|---|---|
| 0–8 min | [Meet the Genie family and try Genie Code](#1-meet-the-databricks-genie-family) |
| 8–16 min | [AI, ML, Deep Learning and Generative AI](#2-understand-the-ai-terminology) |
| 16–25 min | [LLMs, training, inference and tokens](#3-how-does-an-llm-generate-an-answer) |
| 25–36 min | [Context, retrieval and grounding](#4-why-does-context-matter) |
| 36–47 min | [Prompts, hallucinations and verification](#5-how-do-we-get-a-reliable-answer) |
| 47–56 min | [Assistants, agents, tools and MCP](#6-from-an-ai-answer-to-an-ai-agent) |
| 56–60 min | [Review](#7-check-your-understanding) |

**What you need:** A Databricks learning workspace with Genie Code available, and one scratch notebook. No source systems, tables, jobs, Git repository or previous exercise is required. Free Edition can be used where these features and compute are available; availability and usage limits may vary.

---

## 1. Meet the Databricks Genie family

Databricks has AI experiences for different types of users.

```mermaid
flowchart TD
    G["Databricks Genie family"] --> C["Genie Code<br/>Build and troubleshoot"]
    G --> A["Genie Agents<br/>Ask questions about a data domain"]
    G --> O["Genie One<br/>Find and use business data and AI"]
    C --> E["Data engineer or developer"]
    A --> B["Business user or analyst"]
    O --> M["Business user"]
```

| Experience | What it helps with | Example request |
|---|---|---|
| **Genie Code** | Writing, explaining, debugging and generating technical work, including pipelines | "Explain this Python error." |
| **Genie Agents** (formerly Genie Spaces) | Natural-language questions about a configured business domain and its governed data | "Which department had the highest expenses last month?" |
| **Genie One** (formerly Databricks One) | A business-friendly entry point to discover and use shared data, dashboards, apps and AI agents | "Find the finance dashboard and explain the latest numbers." |

A Genie Agent is configured with relevant data, business definitions and example queries. Genie One helps users find and interact with suitable assets. Genie Code is the experience we will focus on when developing and operating data engineering applications.

### 1.1 Open Genie Code

1. Open your Databricks workspace.
2. Create a scratch notebook using **New → Notebook**.
3. Click the **Genie Code** icon in the upper-right corner to open its chat pane.
4. In the pane, open **More → Settings → Actions** and choose **Ask first** instead of Auto-approve. Check that no tool has an always-allow override.
5. Use **New chat** for comparisons that need independent context. When the AI requests an action during a text-only example, choose **Skip**.

> **Keep this notebook isolated.** Use only the small synthetic examples from this lesson. For text-only requests, skip any proposed tool action. Do not allow workspace file edits, writes, job changes or access to real data. If you cannot turn on **Ask first**, read the prompts and expected answers without sending them.

### 1.2 Try it — our first interaction

Paste this into Genie Code:

```text
Explain the following SQL expression in simple English:
SELECT 10 + 5 AS total;

Show the expected output. Do not execute code or use tools.
```

**Expected meaning:** the expression adds 10 and 5 and returns one row called `total`, with the value **15**.

We have just interacted with an AI product. The response comes from a model that processes our text and generates an answer.

```mermaid
flowchart LR
    U["Your request"] --> G["Genie Code"]
    G --> L["Language model"]
    L --> G
    G --> R["Answer or proposed action"]
```

**Important distinction:** Genie Code is an application that uses AI models and can connect them to workspace capabilities. It is not itself the underlying language model. A model generates an answer; the surrounding application can also retrieve context, use tools and manage approvals.

If you don't have Genie Code, read the prompt and the expected meaning. You can still follow the lesson.

---

## 2. Understand the AI terminology

### 2.1 AI, Machine Learning, Deep Learning and Generative AI

These terms describe related ideas, not four separate technologies that must be used together.

| Term | Simple meaning | Example |
|---|---|---|
| **Artificial Intelligence (AI)** | The broad area of making computer systems perform tasks associated with intelligence | Recognizing an image or understanding a question |
| **Machine Learning (ML)** | Learning patterns from examples rather than writing a rule for every situation | Estimating whether a message is spam |
| **Deep Learning** | A type of ML that uses neural networks with multiple layers to learn complex patterns | Recognizing handwritten characters |
| **Generative AI (GenAI)** | Creating content such as text, images or code | Producing a Python function from an English request |
| **Large Language Model (LLM)** | A model trained to process and generate language | Explaining code or generating a SQL query |

```mermaid
flowchart TD
    A["Artificial Intelligence"] --> B["Machine Learning"]
    A --> C["Other AI approaches"]
    B --> D["Deep Learning"]
    B --> E["Other learning approaches"]
    D --> F["Many modern Generative AI models"]
    F --> H["Generative LLMs"]
    F --> I["Image and other generation models"]
```

This is a simplified view of modern AI. Generative AI describes what a model does, not just its architecture. Not every deep learning model generates content; not every AI system learns from data.

### 2.2 How is Machine Learning different from programming?

Imagine classifying incoming messages.

| Ordinary programming | Machine Learning |
|---|---|
| A developer writes an explicit rule: flag messages containing particular words. | A model learns patterns from examples of spam and normal messages. |
| The rule decides the result. | The trained model estimates the result for new messages. |

```mermaid
flowchart LR
    A["Historical messages + known labels"] --> B["Training"]
    B --> C["Trained model"]
    D["New message"] --> C
    C --> E["Spam risk / prediction"]
```

The historical messages are the input data. A **label** is the known class, such as spam or not spam. A **prediction** is the result the model estimates for a new message.

### 2.3 Choose the appropriate approach

| Requirement | Suitable approach | Reason |
|---|---|---|
| Calculate the exact average of a list of numbers | Ordinary programming or SQL | There is an exact calculation |
| Estimate whether a machine is likely to fail tomorrow | Predictive ML | The future outcome is uncertain; past patterns may help |
| Draft a Python script to calculate an average | Generative AI | We want new code from a written request |

**Think about it:** AI can draft the code that calculates an average. Once approved, the calculation itself should run as ordinary, deterministic code.

We will use already-trained language models throughout this module. Training a predictive model or a neural network is not today's objective.

---

## 3. How does an LLM generate an answer?

An LLM learns language and code patterns from large collections of training data. What it learns is represented through internal numerical values called **parameters**.

It is not a database containing every fact in an accurately indexed table.

### 3.1 Training vs inference

```mermaid
flowchart TD
    A["Large collection of training data"] --> B["Learn patterns and adjust parameters"]
    B --> C["Trained LLM"]
    D["Your prompt and context"] --> E["Inference"]
    C --> E
    E --> F["Generated answer"]
```

| | Training | Inference |
|---|---|---|
| **Purpose** | Learn or adapt a model | Use an existing trained model |
| **What happens** | Model parameters are adjusted | The model processes input and generates output |
| **Example** | Learning SQL patterns from many code examples | Explaining the SQL query you send today |

When Genie Code sends a request to a trained language model, that is inference. Giving it a new instruction does not normally retrain the underlying model.

### 3.2 Tokens and next-token prediction

Models process pieces of text called **tokens**. A token can be a word, part of a word, punctuation or another fragment.

For example, the identifier `device_id` might be split into several tokens. Exact tokenization depends on the model.

Modern generative LLMs commonly produce text by predicting one token at a time, using the input and the tokens already generated.

```mermaid
flowchart LR
    A["SELECT COUNT"] --> B["Predict next token"]
    B --> C["Append token"]
    C --> D{"Answer complete?"}
    D -->|No| B
    D -->|Yes| E["Generated SQL"]
```

A possible completion is `SELECT COUNT(*) FROM devices;`. It looks like SQL, but we have not supplied a real table definition. The table name may be only an assumption.

**Input tokens** are processed from your request and available context. **Output tokens** are generated by the model. They affect usage and may affect cost, depending on the service.

### 3.3 Try it — why can responses differ?

Start a new Genie Code chat and send this request. Then send it again in another new chat.

```text
Explain the difference between COUNT(*) and COUNT(DISTINCT device_id)
in two short sentences. Give no code and do not use tools.
```

**Expected idea:** `COUNT(*)` counts rows; `COUNT(DISTINCT device_id)` counts unique, non-null device IDs.

The two answers may use different words, examples or structure. They may also be the same. **Nondeterminism** means output can vary even when the user sends the same prompt, depending on the model, context and generation settings.

For engineering work, compare whether the responses are correct, not whether their wording matches.

---

## 4. Why does context matter?

### 4.1 Prompt vs context

- **Prompt:** What you ask or instruct the AI to do.
- **Context:** Relevant information available to the model while it works on your request.

Consider this small example. The table below is fictional; it does not exist in your workspace.

| Table | Column | Meaning |
|---|---|---|
| `lab_sensor_202` | `device_id` | Identifier of a device |
| `lab_sensor_202` | `reading_clock_utc` | Time when the measurement was recorded |
| `lab_sensor_202` | `temperature_c` | Temperature in Celsius |

### Try it — with and without context

Open a new chat for each prompt.

**Prompt A — missing context**

```text
In a fictional table called lab_sensor_202, which column records
the measurement time? If you do not have the schema, say so.
Do not search or use tools.
```

The supplied prompt does not provide sufficient evidence. The model could ask for details, state its uncertainty or guess.

**Prompt B — context provided**

```text
This is a fictional table called lab_sensor_202.
device_id: identifier of a device
reading_clock_utc: time when the measurement was recorded
temperature_c: temperature in Celsius

Which column records the measurement time? Use only this definition
and do not use tools.
```

**Expected answer:** `reading_clock_utc`.

| What changed? | What did not change? |
|---|---|
| The model received the relevant schema and descriptions. | The underlying model did not need to be retrained. |

### 4.2 Context window

The **context window** is the amount of information a model can process for a request, measured in tokens. The available budget is limited and may also need to accommodate generated output.

```mermaid
flowchart TD
    P["Your prompt"] --> C["Available context"]
    H["Relevant chat history"] --> C
    S["Instructions and selected files"] --> C
    T["Retrieved schema or tool results"] --> C
    C --> M["LLM"]
    M --> R["Response"]
```

The model cannot be assumed to see every table, file or previous conversation. AI applications may select, retrieve, summarize or omit information.

Prefer the **relevant context**, not necessarily the entire repository or every log.

### 4.3 Retrieval, grounding and RAG

Suppose you want to understand a real table rather than the fictional one.

| Concept | Meaning in simple English |
|---|---|
| **Retrieval** | Find relevant information, such as a schema or documentation, and make it available to the model. |
| **Grounding** | Base the answer on that available information rather than unsupported assumptions. |
| **RAG** (Retrieval-Augmented Generation) | An approach in which information is retrieved and supplied to a generative model to help answer a request. |

```mermaid
flowchart LR
    Q["Question"] --> R["Retrieve relevant evidence"]
    D["Schema / documentation"] --> R
    R --> C["Question + retrieved evidence"]
    C --> L["LLM"]
    L --> A["Grounded answer"]
```

In Databricks, Unity Catalog metadata, table descriptions, code and run logs can provide useful context when the AI application has authorized access to them.

In our experiment we supplied the schema manually; we did not build a retrieval system. RAG, retrieval or grounding can improve an answer, but the evidence and result still need verification.

---

## 5. How do we get a reliable answer?

### 5.1 Explain the task clearly

An AI may generate a valid query that answers a different question from the one you intended.

We will use four rows of synthetic device readings.

| device_id | status |
|---|---|
| D1 | OK |
| D1 | OK |
| D2 | OK |
| D3 | FAIL |

**Question:** How many different devices reported an OK status at least once?

- There are three rows with status OK.
- Those rows represent only two distinct devices: D1 and D2.
- Therefore, the correct result is **2**, not 3.

### Try it — weak prompt vs precise prompt

**Weak prompt**

```text
Write SQL to count successful devices. Do not run code or use tools.
```

The term "successful" is unclear. There is no schema and no rule explaining whether to count records or distinct devices.

**Precise prompt** — start a fresh chat.

```text
Act as a data engineering assistant.
Write one read-only Databricks SQL SELECT query using exactly
these inline VALUES, with columns device_id and status:

D1, OK
D1, OK
D2, OK
D3, FAIL

A successful device is a distinct device_id with at least one
record where status equals 'OK'.
Return one column named successful_devices.
Do not create tables, use other data, execute code or use tools.
Explain the counting logic and draft the query.
```

Notice what we supplied.

| Prompt element | In our request |
|---|---|
| Role | Data engineering assistant |
| Goal | Count successful devices |
| Context | Four input rows and their column names |
| Business rule | At least one OK record per distinct device |
| Constraint | Read-only SQL; no execution, writes or external data |
| Output | One named result column |
| Acceptance criteria | The result must equal the independently calculated count of 2 |

We didn't put the expected answer in the prompt. We use it to check what comes back.

### 5.2 Check the generated SQL

Do not run a generated statement until you check that it is one read-only query using only the four supplied values. Use a **SQL cell** in the scratch notebook and attach available compute if needed.

Reference solution:

```sql
-- Inline synthetic values: no stored table is needed.
WITH readings(device_id, status) AS (
  SELECT * FROM VALUES
    ('D1', 'OK'),
    ('D1', 'OK'),
    ('D2', 'OK'),
    ('D3', 'FAIL')
)
-- Count unique IDs, not the number of successful records.
SELECT COUNT(DISTINCT device_id) AS successful_devices
FROM readings
WHERE status = 'OK';
```

Expected output:

| successful_devices |
|---:|
| 2 |

Now compare the correct count with a plausible wrong query (same input):

```sql
WITH readings(device_id, status) AS (
  SELECT * FROM VALUES
    ('D1', 'OK'),
    ('D1', 'OK'),
    ('D2', 'OK'),
    ('D3', 'FAIL')
)
-- Mistake: counts matching records rather than unique devices.
SELECT COUNT(*) AS successful_devices
FROM readings
WHERE status = 'OK';
```

| Query | Result | Meaning |
|---|---:|---|
| `COUNT(DISTINCT device_id)` | **2** | Correct: number of devices |
| `COUNT(*)` | **3** | Incorrect for the requirement: number of records |

Both queries can run without errors. Only one meets the requirement.

If the AI-generated query is incorrect, explain the missed rule and ask Genie Code for a revised draft. Check the result again. If you can't run SQL, check the logic against the four input rows by hand.

### 5.3 AI failure modes

A **hallucination** is unsupported or false information presented as factual. For example, a model claims that a fictional table has a column named `last_updated` even though we have never supplied such a column.

Not every incorrect response is a hallucination. The wrong count above is a business-logic error.

| Problem | What it looks like | What to do |
|---|---|---|
| Missing context | Guesses a table or schema | Supply the actual definition |
| Hallucination | Claims a nonexistent column is real | Check the schema or original evidence |
| Misunderstanding | Counts rows instead of devices | State the precise rule |
| Nondeterminism | Produces different implementations | Test actual behavior |
| Prompt injection | Text inside a document tries to redirect the AI or override rules | Treat external content as data, not authorization |

```mermaid
flowchart LR
    A["AI draft"] --> B["Review logic and constraints"]
    B --> C["Test on known input"]
    C --> D{"Matches acceptance criteria?"}
    D -->|Yes| E["Ready for next step"]
    D -->|No| F["Correct and retest"]
    F --> B
```

A clear prompt improves the chances of good output. Testing tells us whether it is correct.

---

## 6. From an AI answer to an AI agent

### 6.1 Assistant vs agent

| Assistant-like interaction | Agentic interaction |
|---|---|
| Ask for an explanation of a query. | Ask it to investigate why a query failed. |
| Receive an explanation or a code draft. | It can plan, inspect available evidence, use permitted tools and adjust its next step. |
| You decide and perform the next action. | It can perform some approved steps toward the goal. |

These are patterns of interaction, not mutually exclusive types of products. Genie Code can both explain a simple question and perform agentic work when its capabilities, permissions and approvals allow it.

### 6.2 Understand the agent loop

```mermaid
flowchart TD
    G["Goal"] --> P["Plan next step"]
    P --> T["Proposed tool call"]
    T --> A{"Permitted and approved?"}
    A -->|No| S["Stop / ask for guidance"]
    A -->|Yes| O["Execute tool and observe result"]
    O --> D{"Goal achieved?"}
    D -->|No| P
    D -->|Yes| R["Report result and evidence"]
```

| Term | Meaning | Example |
|---|---|---|
| **Goal** | What must be achieved | Find why a notebook failed |
| **Plan** | Steps to achieve it | Read the error, inspect code, suggest a fix |
| **Tool** | An external operation made available to the AI | Read a notebook or execute SQL |
| **Tool call** | A request to use one of those operations | Read the output of a failed cell |
| **Observation** | The result returned by the tool | The actual error message |
| **Guardrail** | A limit controlling what may happen | No writes to production |

A model can explain how to inspect an error, but a tool gives it access to the actual observed error.

### Try it — see an agent's plan

```text
A Python notebook failed with this error:
ZeroDivisionError: division by zero

Plan how to investigate the failure and verify a fix.
For each step, distinguish reading evidence, proposing a change,
running a test and applying a change. Explain which actual tool
actions would need authorization.
Do not use tools, execute code or modify any notebook.
```

A reasonable plan identifies the failing expression, inspects the denominator and its inputs, clarifies the intended behavior for zero, proposes a fix and verifies normal and zero-denominator cases.

You have seen a plan only. No tool was run.

**Optional: see a real tool call.** Do this only if **Ask first** is on. Ask Genie Code to run `SELECT 10 + 5 AS total` in the isolated notebook, with no other actions. Review the exact proposed SQL and approve only the necessary read-only execution if it is clearly within scope. The observed result should be 15. Otherwise skip the execution. This shows the difference between a plan, a tool call and a real tool result.

### 6.3 What is MCP?

**MCP (Model Context Protocol)** is a standard for connecting AI applications to external capabilities and context.

For example, an authorized integration could expose a tool to look up a Git issue, retrieve a ticket description or read documentation. The model can request that tool; permissions and the surrounding system decide whether the action is allowed.

```mermaid
flowchart LR
    A["AI application"] <-->|"MCP interface"| B["Tool / context provider"]
    B --> G["Git repository"]
    B --> T["Ticket system"]
    B --> D["Documentation"]
```

The picture shows what is possible. Your workspace may not have these connectors turned on. We will explore integrations and automation in later lessons where supported.

### 6.4 Where does this fit into data engineering?

| Engineering activity | How AI can help | What we still verify |
|---|---|---|
| Understand a requirement | Summarize and ask clarifying questions | Business rules |
| Develop | Generate SQL, Python or pipeline code | Schema, grain and correctness |
| Test | Suggest cases and draft tests | Independently decided expected results |
| Deploy | Prepare changes and release steps | CI/CD, approvals and target environment |
| Operate | Investigate logs and propose fixes | Evidence, safe recovery and production controls |

Permissions, human review, version control, testing and release controls still matter. Prompt instructions and auto-approval alone do not provide a security boundary.

---

## 7. Check your understanding

1. Which Genie experience supports engineering development, which answers domain-specific business questions, and which is a business-user entry point?
2. What is the difference between ordinary programming, predictive ML and Generative AI?
3. What is an LLM? How are training and inference different?
4. What is a token, and why is the context window limited?
5. Why did supplying the sensor schema make the second prompt easier to answer? How can retrieval help when we do not have the schema?
6. In our device example, why did both SQL queries work but return different results?
7. What is a hallucination? Is every incorrect calculation a hallucination?
8. What changes when an AI application starts using tools to achieve a goal? What role does MCP play?

**Takeaway:** We are not learning AI merely to generate code. We are learning to provide context, guide actions and verify results. In the next lesson, we will apply these foundations to AI-assisted project planning.

## References

- [Databricks — Genie Code](https://docs.databricks.com/aws/en/genie-code/)
- [Databricks — Navigate Genie Code and manage approvals](https://docs.databricks.com/aws/en/genie-code/navigate-genie-code)
- [Databricks — Genie Agents concepts](https://docs.databricks.com/aws/en/genie-agents/concepts)
- [Databricks — Genie One](https://docs.databricks.com/aws/en/genie-one/)
- [Databricks — Free Edition limitations](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations)
