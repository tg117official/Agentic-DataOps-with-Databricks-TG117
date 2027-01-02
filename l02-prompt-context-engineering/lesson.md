# Lesson 2 — Prompt Engineering and Context Engineering

**Agentic Data Engineering with Databricks | 60 minutes**

> How do we get Genie Code to plan **our** pipeline, and not a pipeline it imagined?

## Today at a glance

- **Problem:** a one-line request gives a plan full of guesses.
- **What you do:** improve one request, step by step, until the plan can be checked.
- **Result:** a reviewed plan for the EcomSphere sales pipeline. No pipeline code is written today.

| Time | Step | Idea |
|---|---|---|
| 0–5 min | [Send a one-line request](#step-1--send-a-one-line-request) | Why vague requests fail |
| 5–15 min | [Give the request a structure](#step-2--give-the-request-a-structure) | Prompt structure |
| 15–22 min | [Show the format with examples](#step-3--show-the-format-with-examples) | Zero-shot and few-shot |
| 22–30 min | [Decide how to judge the plan](#step-4--decide-how-to-judge-the-plan) | Acceptance criteria |
| 30–42 min | [Ground the plan in your objects](#step-5--ground-the-plan-in-your-objects) | Context engineering |
| 42–50 min | [Let Genie Code ask questions](#step-6--let-genie-code-ask-questions) | Clarification and planning |
| 50–55 min | [Test the plan against the data](#step-7--test-the-plan-against-the-data) | Verification |
| 55–60 min | [Check your understanding](#check-your-understanding) | Review |

## Words for today

| Term | Meaning |
|---|---|
| **Prompt** | The instruction you give to AI. |
| **Context** | What the AI can see while it answers: your prompt, the chat, and the objects you point to. |
| **Prompt engineering** | Writing the instruction so the task is clear. |
| **Context engineering** | Choosing what information the AI gets for the task. |
| **Grounding** | Basing the answer on real evidence, such as a table's columns. |
| **Acceptance criteria** | Pass or fail checks that a result must meet. |

```mermaid
flowchart LR
    A["Prompt: what to do"] --> C["Genie Code"]
    B["Context: tables and requirements"] --> C
    C --> D["Plan"]
    D --> E["Your checks"]
```

## What you need

- A Databricks learning workspace with Genie Code and serverless compute.
- Permission to create a schema in one catalog.
- The course repository, <https://github.com/tg117official/Agentic-DataOps-with-Databricks-TG117>.

Answers from Genie Code vary. Your wording will differ from your neighbour's. Judge each answer by the checks, not by its words.

---

## Before class — prepare the tables and files

**Who:** you.  
**Starting state:** a workspace you can sign in to.  
**Why:** Genie Code needs real tables and a requirements file to work from.

1. In the workspace sidebar, select **Workspace**, then open your user folder.
2. Select **Create**, then **Git folder**.
3. Paste `https://github.com/tg117official/Agentic-DataOps-with-Databricks-TG117.git` and select **Create Git folder**.  
   *If you already have this folder, open it and pull instead.*
4. Create a Python notebook in your user folder, outside the Git folder, and name it `l02_setup`.
5. Paste this code into the first cell. It creates three small source tables.

```python
CATALOG = "workspace"     # Use a catalog where you can create a schema.
SCHEMA = "tg117_ai_l02"   # A schema used only for this lesson.
S = f"`{CATALOG}`.`{SCHEMA}`"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {S}")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {S}.customer (
  customer_id STRING COMMENT 'Customer key',
  email STRING COMMENT 'Raw email as received',
  status_code STRING
) COMMENT 'Synthetic source: one row per customer'
""")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {S}.orders (
  order_id STRING COMMENT 'Order key',
  customer_id STRING COMMENT 'Refers to customer.customer_id',
  order_status_code STRING,
  total_item_amount DECIMAL(10,2),
  total_discount_amount DECIMAL(10,2),
  total_tax_amount DECIMAL(10,2),
  total_shipping_amount DECIMAL(10,2),
  grand_total_amount DECIMAL(10,2) COMMENT 'Order total sent by the source'
) COMMENT 'Synthetic source: one row per order'
""")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {S}.order_item (
  order_item_id STRING COMMENT 'Order item key',
  order_id STRING COMMENT 'Refers to orders.order_id',
  product_variant_id STRING,
  quantity INT,
  line_total_amount DECIMAL(10,2) COMMENT 'Amount for this line'
) COMMENT 'Synthetic source: one row per order item'
""")

spark.sql(f"""
INSERT OVERWRITE {S}.customer VALUES
  ('C001', ' ASHA.NEW@EXAMPLE.COM ', 'ACTIVE'),
  ('C002', 'rohan@example.com', 'ACTIVE')
""")

spark.sql(f"""
INSERT OVERWRITE {S}.orders VALUES
  ('O001', 'C001', 'PAID', 100.00, 10.00, 18.00, 2.00, 110.00),
  ('O002', 'C002', 'PAID', 100.00, 10.00, 18.00, 2.00, 110.01),
  ('O003', 'C001', 'PAID', 100.00, 10.00, 18.00, 2.00, 110.00),
  ('O004', 'C001', 'PAID', 100.00, 10.00, 18.00, 2.00, 999.00)
""")

spark.sql(f"""
INSERT OVERWRITE {S}.order_item VALUES
  ('OI001', 'O001', 'V001', 2, 110.00),
  ('OI002', 'O002', 'V001', 2, 110.00),
  ('OI003', 'O003', 'V001', 2, 110.00),
  ('OI004', 'O004', 'V001', 2, 110.00)
""")

for name in ["customer", "orders", "order_item"]:
    print(name, spark.table(f"{S}.{name}").count())
```

6. Run the cell.

**Expected:** `customer 2`, `orders 4`, and `order_item 4`. Running the cell again gives the same counts.

7. In the sidebar, select **Catalog**, open `workspace`, then `tg117_ai_l02`, then `orders`.
8. Read the table comment and the column comments.  
   *This descriptive information is metadata. Genie Code can read it.*

---

## Step 1 — Send a one-line request

**Who:** you.  
**Starting state:** the three tables exist.  
**Why:** you need to see what Genie Code assumes when you tell it almost nothing.

1. Create a new Python notebook in your user folder and name it `l02_planning`. Leave it empty.  
   *An empty notebook keeps the setup code out of the chat.*
2. Select the Genie Code icon in the upper-right corner.
3. In the pane, select **More**, then **Settings**. Under **Actions**, select **Ask first**.  
   *You see each action before it happens.*
4. Select **New chat** and send this prompt.

```text
Plan our sales pipeline.
```

> [!IMPORTANT]
> If Genie Code asks to run or change something, do not allow it. Today it only reads and plans.

5. Write down three things the answer assumed that you never said.

**Expected:** a general plan, or general questions. Guesses often include the source systems, the meaning of "sales", and how often it runs. Genie Code may also find your tables by itself. Note that too.

---

## Step 2 — Give the request a structure

A useful prompt answers five questions.

| Part | Question it answers |
|---|---|
| **Goal** | What result do we want? |
| **Context** | What is already true? |
| **Constraints** | What must the AI avoid or respect? |
| **Output** | What shape should the answer have? |
| **Done when** | How will we know it is complete? |

**Who:** you.  
**Starting state:** you have the guesses from the one-line request.  
**Why:** a structured request removes guesses before the AI answers.

1. Select **New chat** and send this prompt.

```text
Goal: Plan a pipeline that produces trusted daily sales figures.

Context: We are data engineers on Databricks. Source data includes
customers, orders and order items. Some records may be wrong.

Constraints: Plan only. Do not write code, run anything, search the
workspace or change anything.

Output: A numbered list of at most 8 steps, one sentence each.

Done when: the plan shows where wrong records go and how the final
figures are checked.
```

**Expected:** a shorter, focused plan that mentions wrong records and a final check. Table and column names are still guessed.

---

## Step 3 — Show the format with examples

| Style | What you give | Use it when |
|---|---|---|
| **Zero-shot** | Instructions only | The task and format are common. |
| **Few-shot** | Instructions and a few examples | You need one particular format. |

**Who:** you.  
**Starting state:** you have a numbered list from a prompt with no examples. That was zero-shot.  
**Why:** a team needs every plan in the same format, so it can be reviewed.

1. Select **New chat** and send this prompt.

```text
Plan a pipeline that produces trusted daily sales figures from
customers, orders and order items. Some records may be wrong.

Plan only. Do not write code, run anything, search the workspace or
change anything. Use at most 8 rows.

Write the plan in the same format as these two example rows.

| Step | Reads | Writes | Check |
|---|---|---|---|
| Load warehouses | source warehouse table | bronze_warehouse | Row count matches the source |
| Validate warehouses | bronze_warehouse | silver_warehouse, quarantine | Each input row is in exactly one output |
```

**Expected:** a table with the columns `Step`, `Reads`, `Writes` and `Check`. The examples are about warehouses. The answer should copy their shape, not their subject.

---

## Step 4 — Decide how to judge the plan

Write your checks **before** you read an answer. A confident answer is easy to accept when you have no checks.

These are the checks for our plan:

| # | The plan passes when it... |
|---:|---|
| 1 | Lists all seven sources. |
| 2 | Loads sources from one configuration table, not one script for each source. |
| 3 | Keeps invalid records in quarantine, with a reason. |
| 4 | States that the sales table has one row per order item. |
| 5 | Compares counts and amounts between layers. |
| 6 | Can run again without duplicate rows. |
| 7 | Writes only to its own schema. |
| 8 | Contains no code and no deployment step. |

**Who:** you.  
**Starting state:** you have a plan in table format.  
**Why:** you need to know what is still missing before you add context.

1. In the chat that holds your table-format plan, send this prompt.

```text
Review your plan against these checks. Answer Pass or Fail for each,
with a short quote from the plan as evidence. Do not rewrite the plan.

1. Lists all seven sources.
2. Loads sources from one configuration table.
3. Keeps invalid records in quarantine, with a reason.
4. States that the sales table has one row per order item.
5. Compares counts and amounts between layers.
6. Can run again without duplicate rows.
7. Writes only to its own schema.
8. Contains no code and no deployment step.
```

2. Read two of the **Pass** answers and look for the quoted words in the plan.  
   *The AI can be generous when it grades its own work.*

**Expected:** several checks fail. Check 1 must fail, because nothing has named seven sources.

---

## Step 5 — Ground the plan in your objects

Better wording cannot supply facts the AI does not have. Context engineering supplies them.

| Context | What it gives |
|---|---|
| Table reference with `@` | Real table names, columns and comments |
| Requirements file | Business rules and engineering requirements |
| Fresh chat | No leftover guesses from earlier answers |

**Who:** you.  
**Starting state:** your plan uses guessed names and fails some checks.  
**Why:** the plan must use your real columns and your real rules.

1. Select **New chat**.
2. In the prompt box, type `@` and select the table `workspace.tg117_ai_l02.customer`.
3. Type `@` again and select `workspace.tg117_ai_l02.orders`.
4. Type `@` again and select `workspace.tg117_ai_l02.order_item`.
5. Type `@` and select the file `sales_pipeline_requirements.md`.

> [!TIP]
> If the file is not in the list, open it in your Git folder under `contracts`, copy all of its text, and paste it at the end of the prompt.

6. Send this prompt.

```text
Plan a pipeline that produces trusted daily sales figures.

Use the referenced tables and the requirements file. Read table
metadata only. Do not write code or change anything. If a fact is
missing, write "not known" instead of guessing.

First list which required sources exist in these tables and which do
not. Then give the plan as a table with the columns Step, Reads,
Writes and Check, in at most 10 rows.
```

7. Approve only actions that read the requirements file or the metadata of the three tables.
8. Compare two column names in the answer with Catalog Explorer.

**Expected:**

- Three sources exist: `customer`, `orders` and `order_item`.
- Four are not in the schema: `product_variant`, `payment`, `shipment` and `order_event`.
- The plan uses real column names, such as `grand_total_amount` and `line_total_amount`.

<details>
<summary><b>What changed, if the model did not</b></summary>

The same model answered. It received table metadata and a requirements file, so it had less to invent.

More context is not always better. Add what the task needs. An unrelated table or an old requirements file can mislead the answer.

</details>

---

## Step 6 — Let Genie Code ask questions

A requirements file is rarely complete. Ask the AI to find the gaps before you accept its plan.

**Who:** you.  
**Starting state:** a grounded plan is in the chat.  
**Why:** a missing answer becomes a silent guess in the code.

1. In the same chat, send this prompt.

```text
Before I accept this plan, ask me up to four questions whose answers
would change the design. Ask only what the tables and the requirements
file do not answer. Do not change the plan yet.
```

2. Reply with the answers below for the topics it asked about. Include both answers even if it did not ask.

```text
The pipeline runs once a day.
When a rejected order is corrected at the source, the next run accepts
it. The earlier rejection stays in the history.
```

3. Send this prompt.

```text
Update the plan with my answers. Then review it against these checks,
with Pass or Fail and a short quote for each. Do not write code.

1. Lists all seven sources.
2. Loads sources from one configuration table.
3. Keeps invalid records in quarantine, with a reason.
4. States that the sales table has one row per order item.
5. Compares counts and amounts between layers.
6. Can run again without duplicate rows.
7. Writes only to its own schema.
8. Contains no code and no deployment step.
```

4. Read the updated plan yourself and mark each check.
5. For each check that fails, tell Genie Code what is missing and ask it to correct that row.

**Expected:** all eight checks pass. The plan runs daily and keeps rejection history.

---

## Step 7 — Test the plan against the data

**Who:** you.  
**Starting state:** a plan that passes the checks.  
**Why:** a good-looking plan does not prove that the rules give the right number.

1. In the same chat, send this prompt.

```text
Write one read-only SQL query on the referenced tables. Return
all_lines, all_amount, valid_lines and valid_amount, using the
validity rules in the requirements file. Do not run it.
```

2. Read the query. Check that it only selects, and that it uses the 0.01 allowance.
3. Paste the query into a new cell in `l02_planning` and run it.
4. Compare your result with this table.

| all_lines | all_amount | valid_lines | valid_amount |
|---:|---:|---:|---:|
| 4 | 440.00 | 3 | 330.00 |

**Expected:** the values match. The difference is item `OI004`, which belongs to the wrong order `O004`.

<details>
<summary><b>Reference query, if yours gives different values</b></summary>

```sql
SELECT
  COUNT(*) AS all_lines,
  SUM(i.line_total_amount) AS all_amount,
  COUNT(v.order_id) AS valid_lines,
  SUM(CASE WHEN v.order_id IS NOT NULL THEN i.line_total_amount END) AS valid_amount
FROM workspace.tg117_ai_l02.order_item AS i
LEFT JOIN (
  SELECT order_id
  FROM workspace.tg117_ai_l02.orders
  WHERE ABS(grand_total_amount - (total_item_amount - total_discount_amount
            + total_tax_amount + total_shipping_amount)) <= 0.01
) AS v
  ON i.order_id = v.order_id;
```

</details>

5. Copy your final plan into a Markdown cell in `l02_planning`.  
   *The chat is not your project record.*

---

## Check your understanding

1. Name the five parts of a structured prompt.
2. When would you use few-shot instead of zero-shot?
3. Why do you write acceptance checks before reading an answer?
4. What did the `@` references add that better wording could not?
5. The AI marked its own plan as Pass. Why is that not enough?

**Takeaway:** a clear prompt says what to do. Good context says what is true. Your checks decide whether the result is acceptable.

---

## Databricks references

- [Tips to improve Genie Code responses](https://docs.databricks.com/aws/en/genie-code/tips)
- [Navigate Genie Code](https://docs.databricks.com/aws/en/genie-code/navigate-genie-code)
- [Create and manage Git folders](https://docs.databricks.com/aws/en/repos/git-operations-with-repos)
