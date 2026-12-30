# Lesson 1 — AI Foundations for Data Engineers

**60 minutes · Databricks notebook and Genie Code**

## Today at a glance

**The problem**

- AI can write an incremental query in seconds.
- A query can run without errors and still load the wrong rows.

**What you build**

- A weak prompt and a complete prompt for the same task.
- A check that proves whether the answer is correct.

**What you will see**

| Run | What happens | Result |
|---|---|---|
| Weak prompt | The AI has to guess | Assumptions you never gave |
| Complete prompt | The AI follows your rules | 2 rows, total 170.00 |
| Flawed query | It runs without errors | 3 rows, total 290.00 |
| Corrected query | You give the evidence | 2 rows, total 170.00 |

**Approaches, one after the other**

| Approach | What it is | What it still can't do |
|---|---|---|
| **1. One line.** Step 2. | "Create an incremental ingestion query" | Know your keys, times, or rules |
| **2. Full context.** Steps 3–4. | Rules and expected output in the prompt | Prove its own answer |
| **3. Context and a check.** Step 5. | You test the answer against known rows | Replace your judgement |

| Time | What you do | Section |
|---|---|---|
| 0–10 min | Compare two ways of working | [Two ways of working](#two-ways-of-working) |
| 10–25 min | Learn how a model works and try a weak prompt | [How a model handles a request](#how-a-model-handles-a-request) |
| 25–35 min | Compare assistants and agents | [Assistants, agents, and Genie](#assistants-agents-and-genie) |
| 35–50 min | Give context, run, check, and correct | [Step 3](#step-3--ask-for-a-plan-with-full-context) |
| 50–60 min | Review your part in the work | [Where AI fits](#where-ai-fits) |

## Two ways of working

| Task | Conventional work | AI-assisted work |
|---|---|---|
| Understand a requirement | You read and take notes | You ask AI to summarize, then confirm it |
| Write a query | You write it | AI drafts it, you review it |
| Fix an error | You read logs and search | AI suggests a cause, you check it |
| Decide it is correct | You test | **You still test** |

## What you will build

| Object | What it is | Why it exists |
|---|---|---|
| `orders_l01` | Temporary view with five order rows | Small enough to check by eye |
| `result_l01` | Temporary view with the AI's answer | One place to check any answer |

| Term | What it means |
|---|---|
| **Watermark** | The update time you have safely loaded up to |
| **Overlap** | Extra time read again, to catch late rows |
| **Upper bound** | A fixed end time for this run |

## What you need

| Item | Value in this lesson | Where you get it |
|---|---|---|
| Workspace | Databricks Free Edition or your training workspace | Your Databricks sign-in |
| Assistant | Genie Code | The sparkle icon, upper right |
| Data | Five rows | Step 1 |

> [!NOTE]
> Genie Code has a free monthly allowance for each user. Paid use starts after it.

---

## Exercise

### Step 1 — Create the test rows

**Who:** you.  
**Starting state:** you are signed in to the workspace.  
**Why:** known rows let you decide whether any answer is right.

1. Click **New**, then **Notebook**.
2. Select **SQL** as the notebook language, next to the notebook name.
3. Run this in the first cell. It creates five order rows in a temporary view:

```sql
CREATE OR REPLACE TEMPORARY VIEW orders_l01 AS
SELECT order_id, CAST(updated_at AS TIMESTAMP) AS updated_at, CAST(amount AS DECIMAL(10,2)) AS amount
FROM VALUES
  ('O101', '2026-01-10 09:20:00', 80.00),
  ('O102', '2026-01-10 09:45:00', 50.00),
  ('O103', '2026-01-10 10:15:00', 100.00),
  ('O103', '2026-01-10 10:40:00', 120.00),
  ('O104', '2026-01-10 11:05:00', 70.00)
AS t(order_id, updated_at, amount);
```

4. Run this in a new cell:

```sql
SELECT * FROM orders_l01 ORDER BY updated_at;
```

**Expected:** 5 rows. `O103` appears twice, because the order changed.

## How a model handles a request

| Word | Meaning | Data engineering example |
|---|---|---|
| **AI** | Software that does tasks that need judgement | Any of the three below |
| **Machine learning** | Learns patterns from data | Predict which job will run late |
| **Generative AI** | Creates new content | Write SQL from a description |
| **LLM** | A large language model, the engine of generative AI | The model behind Genie Code |
| **Token** | A small piece of text the model reads or writes | Longer prompts and answers use more |
| **Context window** | How much text the model can use at once | Your prompt, files, and earlier chat |
| **Training** | Building the model, done before you use it | Not part of this course |
| **Inference** | The model answering your request | Each prompt you send |

```mermaid
flowchart LR
    A["Your prompt"] --> C["Context"]
    B["Workspace information<br/>tables, files, chat"] --> C
    C --> D["LLM predicts the answer<br/>token by token"]
    D --> E["You check it"]
```

- The model predicts likely text. It does not know your business rules unless they are in the context.
- Looking up workspace information and adding it to the context is called **retrieval**.
- Retrieval follows your permissions. Good table names, comments, and access rules give better, safer context.

| A good prompt has | Question it answers |
|---|---|
| **Role** | Who should the AI act as? |
| **Instruction** | What should it do? |
| **Context** | What data and rules apply? |
| **Constraints** | What must it not do? |
| **Expected output** | What should come back? |

| Limit | What you see |
|---|---|
| **Hallucination** | A confident answer that is false, such as a column that does not exist |
| **Nondeterministic output** | The same prompt gives a different answer |
| **Limited context** | It misses a rule it was never given |

### Step 2 — Try a weak prompt

**Who:** you.  
**Starting state:** `orders_l01` has 5 rows.  
**Why:** you see what the AI guesses when you say very little.

> [!IMPORTANT]
> If Genie Code asks to run a tool in this step, click **Skip**. You are only reading the answer.

1. Click the sparkle icon in the upper-right corner to open Genie Code.
2. Click **New chat** at the top of the pane.
3. Send this prompt:

```text
Create an incremental ingestion query.
```

4. Write down every choice it made that you never gave.

**Expected:** an answer built on guesses or a question back to you. Look for invented table names, key, time column, or window.

<details>
<summary><b>Your answer looks different from your neighbour's</b></summary>

That is normal. The output is nondeterministic. Compare the assumptions, not the wording.

</details>

## Assistants, agents, and Genie

| | Assistant | Agent |
|---|---|---|
| What it does | Answers or drafts | Plans and carries out steps |
| Uses tools | Rarely | Yes, such as running a cell or reading a table |
| You must | Check the answer | Check the plan, the actions, and the answer |

```mermaid
flowchart LR
    A["Goal"] --> B["Plan"]
    B --> C["Tool call"]
    C --> D["Observation: the tool's result"]
    D --> B
    C -.-> E["Your approval"]
```

- A **tool call** is the AI asking to do something, such as run SQL.
- An **observation** is what comes back.
- **Approval** is your chance to allow or stop an action.

| Product | Who uses it | For what |
|---|---|---|
| **Genie Code** | Engineers | Code, debugging, pipelines |
| **Genie Agents** (formerly Genie Spaces) | Business users | Questions about data in one subject area |
| **Genie One** (formerly Databricks One) | Business users | One entry point to data, agents, and dashboards |

### Step 3 — Ask for a plan with full context

**Who:** you.  
**Starting state:** `orders_l01` has 5 rows.  
**Why:** reviewing a plan is cheaper than repairing code.

1. Click **New chat**, so the weak prompt is not part of the context.
2. Send this prompt:

```text
You are helping a data engineer. Explain your plan first. Do not write or run code yet.

Source: temporary view orders_l01 (order_id, updated_at, amount). All times are UTC.
Business key: order_id. The latest updated_at wins.
Last saved watermark: 2026-01-10 10:00:00.
Overlap: 30 minutes.
Upper bound for this run: 2026-01-10 11:00:00, fixed. Do not use the current time.
Include rows where updated_at is after (watermark minus overlap)
and at or before the upper bound.
Output: one row per order_id in a temporary view named result_l01.

List your assumptions and anything that is unclear.
```

3. Compare the plan with this table:

| Check | A good plan says |
|---|---|
| Window start | 09:30 |
| Window end | 11:00, fixed |
| Order of work | Filter the window, then keep the latest row per `order_id` |
| Duplicates | One row per `order_id` |
| Saving progress | Nothing is saved in this exercise |

4. Reply with a correction for any line that differs.

**Expected:** a plan you agree with, and no code run.

### Step 4 — Generate, run, and check

**Who:** you.  
**Starting state:** you agree with the plan.  
**Why:** only a check against known rows proves the answer.

1. Send this in the same chat:

```text
Now write one SQL statement that creates result_l01, following the plan. Add short comments. Do not run it.
```

2. Read the code and find the window start, the window end, and the duplicate rule.
3. Copy the code into a new cell and run it.
4. Run this check in a new cell:

```sql
SELECT order_id, updated_at, amount FROM result_l01 ORDER BY order_id;
```

**Expected:** 2 rows: `O102` with 50.00 and `O103` with 120.00.

5. Run this second check in a new cell:

```sql
SELECT COUNT(*) AS order_count, SUM(amount) AS total_amount FROM result_l01;
```

**Expected:** 2 and 170.00.

| Row | Why it is in or out |
|---|---|
| `O101` 09:20 | Out: before 09:30 |
| `O102` 09:45 | In: read again because of the overlap |
| `O103` 10:15 | Replaced by the 10:40 version |
| `O103` 10:40 | In: latest version |
| `O104` 11:05 | Out: after the upper bound, so a later run takes it |

<details>
<summary><b>Your result is not 2 rows and 170.00</b></summary>

1. Send the AI the rows you got and the rows you expected.
2. Ask it to explain the difference before it changes the code.
3. Run both checks again.

If it still fails, use this query:

```sql
CREATE OR REPLACE TEMPORARY VIEW result_l01 AS
SELECT order_id, updated_at, amount
FROM orders_l01
WHERE updated_at > TIMESTAMP '2026-01-10 10:00:00' - INTERVAL 30 MINUTES  -- window start
  AND updated_at <= TIMESTAMP '2026-01-10 11:00:00'                       -- fixed window end
QUALIFY ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY updated_at DESC) = 1;  -- latest version
```

</details>

### Step 5 — Catch a plausible wrong answer

**Who:** you.  
**Starting state:** `result_l01` shows 2 rows and 170.00.  
**Why:** wrong code often looks reasonable and runs without errors.

1. Run this query in a new cell. It is written to look like a normal AI answer:

```sql
-- Load only the new orders since the last run
CREATE OR REPLACE TEMPORARY VIEW result_l01 AS
SELECT order_id, updated_at, amount
FROM orders_l01
WHERE updated_at > TIMESTAMP '2026-01-10 10:00:00';
```

2. Run this check in a new cell:

```sql
SELECT order_id, updated_at, amount FROM result_l01 ORDER BY order_id, updated_at;
```

**Expected:** 3 rows with a total of 290.00: `O103` twice and `O104`. `O102` is missing.

3. Find the three faults before you read the next item.
4. Send the query to Genie Code with this prompt, pasting the query under it:

```text
This query should return O102 (50.00) and O103 (120.00), total 170.00.
It returns O103 twice and O104, total 290.00, and misses O102.
Watermark 10:00, overlap 30 minutes, fixed upper bound 11:00, latest row per order_id.
Explain each cause, then give the corrected SQL. Do not run it.
```

5. Run the corrected SQL in a new cell.
6. Run this check in a new cell:

```sql
SELECT COUNT(*) AS order_count, SUM(amount) AS total_amount FROM result_l01;
```

**Expected:** 2 and 170.00.

<details>
<summary><b>The three faults</b></summary>

| Fault | Effect |
|---|---|
| No overlap | `O102` is missed |
| No upper bound | `O104` is taken early |
| No duplicate rule | `O103` is counted twice |

</details>

### Start again

1. Run the cell from Step 1 that creates `orders_l01`. Temporary views disappear when the session ends, and no table is created.

## Where AI fits

| Stage | AI can help | You remain responsible for |
|---|---|---|
| Requirements | Summarize and question | What the business means |
| Design | Propose options | The choice and its cost |
| Code | Draft and explain | Correctness and security |
| Test | Suggest cases | The expected results |
| Operate | Read logs, suggest causes | The recovery decision |

## Check your understanding

1. Why did the weak prompt produce guesses?
2. What is the difference between an assistant and an agent?
3. A query runs without errors. Why is that not proof?

## FAQ

<details>
<summary><b>Does a longer prompt always give a better answer?</b></summary>

No. Relevant facts help. Unrelated text uses the context window and can distract the model.

</details>

<details>
<summary><b>If the AI is wrong sometimes, why use it?</b></summary>

It drafts and explains quickly. The time is saved only when checking is cheaper than writing from nothing.

</details>

<details>
<summary><b>Do tables created by the AI follow my permissions?</b></summary>

Genie Code works with your access. It can do what you can do, so read an action before you allow it.

</details>

## References

- [Genie Code](https://docs.databricks.com/aws/en/genie-code/)
- [Get coding help from Genie Code](https://docs.databricks.com/aws/en/notebooks/code-assistant)
- [Genie Agents](https://docs.databricks.com/aws/en/genie-agents/)
- [Genie One](https://docs.databricks.com/aws/en/genie-one/)
