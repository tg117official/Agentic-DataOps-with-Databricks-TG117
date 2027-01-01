# Lesson 01 — AI Foundations and Databricks Genie

**TG117 | AI for Data Engineering | 60 minutes**

AI is more useful when we understand how it works, why it sometimes makes mistakes and how it can interact with actual systems.

By the end of this lesson, you should be able to explain how an LLM learns and generates a response, improve and verify its answers, distinguish agents from conventional automation, and explain why Databricks Genie is useful to a data engineer.

## Learning path

| Time | Topic |
|---|---|
| 0–5 min | 1. AI, Machine Learning, Deep Learning and Generative AI |
| 5–21 min | 2. LLMs, training data, parameters, training and inference |
| 21–30 min | 3. Tokens, next-token generation, context, attention and sampling |
| 30–40 min | 4. Prompt engineering, context window, grounding and hallucination |
| 40–50 min | 5. Foundation models, model serving, tools, agents and enterprise AI |
| 50–57 min | 6. Databricks Genie: work with actual data |
| 57–60 min | 7. Quick understanding check |

**Requirements**

- A web-based AI application: ChatGPT, Gemini or Claude. Choose any one.
- A Databricks learning workspace with Genie Code and available compute (Free Edition is suitable, subject to its quotas and feature availability).
- A small sample table. Prepare it using the setup in [Section 6.2](#62-prepare-the-sample-table) before the live exercise.
- No previous EcomSphere code or AI development experience is necessary.

Follow the learning path in order. Activities marked **Try it** and the additional practice questions are for independent exploration; the worked examples are sufficient for the live lesson.

The classroom activities use synthetic data only. Never paste company data, private code, production logs, credentials or personal information into an AI service that your organization has not approved.

---

## 1. Artificial Intelligence, Machine Learning and Generative AI

### 1.1 Artificial Intelligence (AI)

**AI** is a broad field concerned with building systems that can perform tasks associated with human intelligence, such as understanding language, finding patterns, planning actions or making decisions.

AI is not limited to learning from data.

| AI approach | How it works | Example |
|---|---|---|
| Rule-based or symbolic AI | Uses explicitly defined rules and logical reasoning. | An expert system recommends diagnostic checks from known symptoms. |
| Search and planning | Explores possible actions or paths to achieve an objective. | A system finds a suitable route through a network of roads. |
| Machine Learning | Learns patterns from examples instead of requiring every decision rule to be written manually. | Predict whether an order is likely to arrive late. |

A traditional `if` statement or a data quality filter is not automatically AI. Some AI systems also combine these approaches.

### 1.2 Machine Learning, Deep Learning and Generative AI

- **Machine Learning (ML):** A branch of AI in which a mathematical model learns patterns from data and uses them to make predictions or perform other tasks.
- **Deep Learning:** A type of ML that uses neural networks with multiple layers of mathematical operations to learn complex relationships. It is particularly useful for language, images and speech.
- **Generative AI (GenAI):** AI that generates content, such as text, code, images or audio, from an input. Many modern generative AI systems use deep learning.

A **neural network** is a mathematical system made of connected processing units arranged in layers. The connections and computations help transform inputs into useful outputs.

```mermaid
flowchart TD
    AI["Artificial Intelligence"] --> ML["Machine Learning"]
    AI --> Other["Other AI approaches"]
    Other --> Rules["Rules and logical reasoning"]
    Other --> Search["Search and planning"]
    ML --> DL["Deep Learning"]
    DL --> Gen["Many modern Generative AI models"]
    DL --> Predict["Other deep learning models"]
    Gen --> LLM["Generative language models"]
    Gen --> Media["Image, audio and other generation"]
```

*This is a simplified conceptual view. Generative AI describes what a system can do, not one specific model architecture.*

### 1.3 Which approach should we use?

| Requirement | Suitable approach | Why? |
|---|---|---|
| Calculate the total amount of completed orders | SQL / traditional programming | The business rule is known and the result must be exact. |
| Predict whether a delivery will be late | Predictive ML | The outcome can be estimated from historical data. |
| Generate a SQL query from a business description | Generative AI | The required output is new code. |

**Key idea:** We do not need AI for every operation. Use conventional programming when the rules are clear. AI is useful when we need to interpret language, learn patterns or handle less predictable problems.

### Activity — see generative AI in action

Open a new AI chat and paste:

```text
Write a SQL query to calculate recognized revenue.

The table orders has columns order_id, status and amount.
Only orders with status 'Completed' contribute to recognized revenue.

Return one SQL query and explain the filter in one sentence.
Do not execute code or access external systems.
```

A valid result:

```sql
SELECT SUM(amount) AS recognized_revenue
FROM orders
WHERE status = 'Completed';
```

The AI generates the query. It does not need to know the actual order amounts to write it. SQL will calculate the result when it runs against the data.

If your AI generates different but equivalent SQL, verify that it applies the same business rule rather than expecting identical wording.

---

## 2. Large Language Models, Parameters, Training and Inference

### 2.1 What is a language model?

A **language model** is a mathematical model that learns relationships in language and uses them to predict language-related outputs.

A mathematical model takes an input, applies numerical calculations and produces an output. In a generative language model, these calculations help predict possible next pieces of text.

Modern generative language models can produce text or code by predicting what is likely to appear next.

Consider these examples:

| Incomplete text | A possible continuation |
|---|---|
| The capital of France is | Paris |
| `SELECT customer_id` | `FROM` |
| `import pyspark.sql.functions as` | `F` |

The model learns more than single word relationships. It can learn grammar, programming syntax, common meanings, relationships between ideas and patterns that help it follow instructions.

A **Large Language Model (LLM)** is a language model of substantial scale, typically with a very large number of internal learned values called parameters. Producing such models also normally requires large training datasets and substantial computing resources. There is no universal number of parameters that makes a model an LLM.

Language models used by ChatGPT, Gemini and Claude are examples. The chat application is not the model itself: it adds an interface, conversation management and, in some cases, tools.

**Why can an LLM generate code it has not seen before?**

It can combine learned patterns in new ways. It does not need to retrieve the exact program from a database. It may also memorize some examples from training, so it is inaccurate to say that models never memorize data.

### 2.2 What is training data, and what are learned patterns?

**Training data** is the collection of examples used to help a model learn.

A general-purpose language model may be trained using text, code, documentation, instructional examples and other permitted data. The actual mix differs between models.

Take a small illustrative training dataset:

```sql
SELECT * FROM customers;
SELECT * FROM products;
SELECT * FROM orders;
SELECT * FROM payments;
```

The model may learn relationships including:

- `SELECT` introduces a SQL query.
- `*` can represent all columns in a suitable context.
- `FROM` commonly follows a selected set of columns.
- A table name commonly follows `FROM`.

A **learned pattern** is a relationship captured from multiple examples by the model's mathematical calculations. These relationships are not manually written SQL rules.

After exposure to many examples, a model may be able to generate:

```sql
SELECT * FROM warehouses;
```

Even if this exact statement was not present in the training dataset.

**Training data vs test data:** training examples are used to adjust the model. Test data is kept separate to evaluate how well the trained model handles unseen examples.

### 2.3 What are model parameters?

**Parameters are internal numerical values that influence how a model processes information and makes predictions.** Neural networks use values such as weights and biases in their mathematical operations.

A parameter is not a word, a fact, a SQL statement or an individual business rule.

#### A simple analogy: learning to drive

A driver considers information such as vehicle speed, distance from another vehicle and road conditions. With experience, the driver improves the way different observations influence decisions.

A mathematical model also has values that influence how it processes inputs. Unlike the human driver, the model uses numerical calculations.

To see what a numerical weight means, consider one hypothetical calculation.

| Input value | Weight (parameter) | Calculated contribution |
|---:|---:|---:|
| 2 | 0.3 | 0.6 |
| 2 | 0.8 | 1.6 |

The input stays the same. Changing the weight changes its contribution to the calculation.

- A **weight** multiplies or scales an input to a mathematical operation.
- A **bias** is an added numerical value that shifts the result. For instance, adding a bias of 0.1 to the contribution 0.6 gives 0.7. Here the term bias has a mathematical meaning.

Both are examples of trainable parameters.

Real neural networks perform many interconnected mathematical operations. An LLM's individual parameters do not correspond neatly to human concepts such as a particular SQL keyword. The learned information is distributed across many parameters working together.

```mermaid
flowchart LR
    I["Input information"] --> C["Mathematical calculations"]
    P["Internal parameters: weights and biases"] --> C
    C --> O["Model prediction"]
```

They are called **internal** because these values belong to the model rather than being supplied as part of every user request.

A model with seven billion parameters contains seven billion learned values, not seven billion words or facts.

### 2.4 What happens during training?

**Training** is the process of adjusting a model's parameters using examples so that it becomes better at the task it is being trained to perform.

For many generative language models, a major training task is predicting the next token from preceding tokens. A **token** is a small unit of text, explained further in Section 3.

Let's use the earlier SQL example.

#### Step 1 — Provide a training example

```sql
SELECT * FROM customers;
```

Give the model the prefix `SELECT *`. The expected continuation in this training example is `FROM`.

#### Step 2 — Make a prediction using the current parameters

The model calculates probabilities for possible next tokens.

#### Step 3 — Compare its prediction with the expected token

If the model gives `FROM` a low probability, the prediction is poor for this training example.

**Loss** is a numerical measure of how poorly the model's predictions match the training objective.

In next-token training, loss is calculated using the probability assigned to the actual next token. It is not simply a count of correct or incorrect answers.

#### Step 4 — Adjust the parameters

A training algorithm uses the loss to estimate which changes to the parameters could improve predictions. An **optimizer** is the algorithm that applies these updates.

People do not manually assign billions of numbers. These updates are computed during training.

#### Step 5 — Repeat

The model processes many examples, calculates loss and updates parameters repeatedly.

```mermaid
flowchart TD
    A["Training example"] --> B["Predict using current parameters"]
    B --> C["Compare with the expected token"]
    C --> D["Calculate loss"]
    D --> E["Update parameters using optimizer"]
    E --> F{"Training complete?"}
    F -->|No| G["Process more examples"]
    G --> B
    F -->|Yes| H["Trained model"]
```

Here are hypothetical predictions for the same prefix, `SELECT *`.

| Possible next token | Earlier in training | After learning relevant patterns |
|---|---:|---:|
| FROM | 20% | 90% |
| WHERE | 45% | 4% |
| JOIN | 20% | 3% |
| Other tokens | 15% | 3% |

These numbers are example **output probabilities**, not parameter values. They illustrate the kind of improvement training aims to achieve. Actual training is much more complex, and improvements are not guaranteed on every example.

A trained model is not automatically correct. Its quality must be evaluated separately.

### 2.5 What happens during inference?

**Inference** means using an already-trained model to process a new input and produce an output.

When we ask an LLM to write code in a chat, we are performing inference. Normally, its learned parameters remain unchanged during that request.

```mermaid
flowchart LR
    subgraph T["Training"]
        Data["Training data"] --> Learn["Learn and update parameters"]
        Learn --> Model["Trained model"]
    end
    subgraph I["Inference"]
        Prompt["New user request"] --> Process["Use trained parameters"]
        Process --> Response["Generated response"]
    end
    Model --> Process
```

| Training | Inference |
|---|---|
| Learns from examples. | Uses learned patterns. |
| Adjusts model parameters. | Normally does not adjust parameters. |
| Usually requires significant computing resources. | Requires computation for each request. |
| Produces a trained or improved model. | Produces an answer, prediction or other result. |

### 2.6 Why do different models perform differently?

Two models given exactly the same prompt and context may not perform equally well.

| Factor | What differs between models? |
|---|---|
| Training data | Quality, coverage and relevance of the training examples. |
| Parameters and model size | How much and what the model can potentially represent. A larger model is not automatically better. |
| Model architecture | The design of the internal mathematical components. |
| Training methodology | The way learning and later improvements are carried out. |
| Context handling | How effectively the model uses the available information. |

**Model selection** means choosing a model based on the task, quality required, response time, cost and available capabilities. A model suitable for generating short SQL queries may not be the best model for investigating an entire application.

**Explain it back:** If an LLM generated an unfamiliar PySpark program, has it retrieved an exact stored program? Why might two models produce code of different quality?

---

## 3. How an LLM Generates a Response

### 3.1 Tokens and tokenization

A **token** is a small unit of text that a model processes. It may be a word, part of a word, punctuation, whitespace or another fragment.

A **tokenizer** converts text into a sequence of numerical token identifiers that the model can process.

```mermaid
flowchart LR
    A["Text: SELECT order_id FROM orders"] --> B["Tokenizer"]
    B --> C["Token identifiers"]
    C --> D["Language model"]
```

For example, `order_id` might be represented by multiple tokens. The exact token boundaries and IDs depend on the tokenizer.

- **Input tokens:** Tokens supplied to the model through prompts, instructions, conversation history and other context.
- **Output tokens:** Tokens generated by the model in its response.

Tokens influence context capacity, generation time and often model usage costs.

### 3.2 Next-token prediction and autoregressive generation

Modern generative LLMs commonly generate output one token at a time, using previous tokens to predict the next one.

Suppose the task is to write a SQL query.

| Step | Text generated so far | Example next token |
|---|---|---|
| 1 | Nothing yet | `SELECT` |
| 2 | `SELECT` | ` *` |
| 3 | `SELECT *` | ` FROM` |
| 4 | `SELECT * FROM` | ` orders` |
| 5 | `SELECT * FROM orders` | `;` |

*Illustrative token boundaries, not the output of a particular tokenizer.*

Each newly generated token contributes to the context used to predict the following token. This repeating mechanism is called **autoregressive generation**.

```mermaid
flowchart TD
    P["Original prompt and available context"] --> C["Model processes current context"]
    M["Trained parameters"] --> C
    C --> N["Calculate possible next-token probabilities"]
    N --> S["Select next token"]
    S --> A["Append new token"]
    A --> E{"Stopping point reached?"}
    E -->|No| C
    E -->|Yes| R["Complete response"]
```

A chat application may display these tokens progressively through **streaming**: returning generated output in small pieces instead of waiting for the entire response.

Some models perform additional reasoning computations or call tools before returning the final response. More computation can take longer, but does not guarantee correctness.

### 3.3 Context and attention

**Context** is the information available to the model for the current request.

It may include:

- The user prompt and application instructions.
- Available previous messages.
- Relevant schema definitions, business rules, code and documents.
- Results returned by tools.
- Text already generated for the current response.

**Attention** is a mathematical mechanism that helps a neural network process relationships between tokens, giving different weight to different parts of the input during its calculations.

Consider a request to explain referential integrity. The available context contains several rules:

| Information available | Relevance to this particular question |
|---|---|
| Customer email must be valid | Low |
| Every order must reference a valid customer | High |
| Every order item must reference a valid order | High |
| Product amount must be non-negative | Low |

The model needs to use the appropriate relationships from the information it has.

The table shows relevance from a human perspective; actual attention weights are computed inside the model and are not a conscious decision to select or discard whole rules.

**Difference:** Context is what is available to the model. Attention helps the model process relationships in that context. Neither changes the learned parameters during ordinary inference.

### 3.4 Sampling, temperature and different responses

For the input:

> A data engineer is responsible for...

A hypothetical model might calculate:

| Possible next token | Probability |
|---|---:|
| building | 50% |
| managing | 30% |
| designing | 20% |

The model does not always select the token with the highest probability.

**Sampling** is a method of selecting a token using a probability distribution. Another method is to deterministically select the highest-probability token.

**Temperature** is a generation setting that changes how strongly higher-probability tokens are favoured. It changes the distribution used for token selection; it does not change trained model parameters or add knowledge.

| Lower temperature | Higher temperature |
|---|---|
| Usually favours more probable tokens more strongly. | Usually gives less probable tokens a greater chance. |
| Responses tend to be more predictable. | Responses tend to be more varied. |

```mermaid
flowchart LR
    A["Same prompt and model"] --> B["Next-token probabilities"]
    B --> C["Selection: building"]
    B --> D["Selection: managing"]
    C --> E["A response about building pipelines"]
    D --> F["A response about managing infrastructure"]
```

**Nondeterminism** means that repeated executions may produce different outputs. Sampling is one cause; application context, model versions and execution details can also differ.

A lower temperature may produce more consistent responses. It does not guarantee factual correctness.

### Try it — optional exploration

Send the following prompt in two fresh chats with the same selected model.

```text
Complete this sentence in exactly one sentence:
A data engineer is responsible for...
```

Compare the answers. They may be identical or different. A difference illustrates output variability, but a chat application's hidden context and settings may differ, so this is not a controlled experiment on sampling alone.

**Explain it back:** Does generating a different answer mean the model was trained again? What changes when temperature is changed?

---

## 4. Improving and Verifying AI Responses

### 4.1 Prompt engineering

A **prompt** is the input that communicates a question or task to an AI application.

**Prompt engineering** is the practice of designing that input so that the AI understands the task, requirements, limits and expected result.

A useful prompt answers:

| Element | Question to answer |
|---|---|
| Objective | What should the AI do? |
| Context | What information does it need? |
| Constraints | What rules must it follow? |
| Output | In what form should it respond? |

### Activity — compare two prompts

Use separate fresh chats, without web search or connected company tools.

**Prompt A**

```text
Write a SQL query to calculate recognized revenue for our orders.
Mention any missing information or assumptions.
Do not search or run anything.
```

The model does not know our actual schema, order statuses or revenue rules. It may ask questions or draft a query based on assumptions.

**Prompt B**

```text
Write one read-only SQL query for a table named orders.

The table has exactly these columns:
- order_id: unique order identifier
- status: Completed, Cancelled or Pending
- amount: order amount

Business rule: recognized revenue is the sum of amount
for Completed orders only. One row represents one order.

Return one result named recognized_revenue.
Use the supplied column names. Do not search or execute code.
Explain the calculation in one sentence.
```

Expected query:

```sql
SELECT SUM(amount) AS recognized_revenue
FROM orders
WHERE status = 'Completed';
```

| Prompt A | Prompt B |
|---|---|
| Requires assumptions or clarification. | Provides an exact schema and business definition. |
| Success criteria are unclear. | Defines the expected calculation and output. |

The second prompt gives the model better instructions and context. The underlying model was not retrained.

### 4.2 Context window and context engineering

A **context window** is the limited token capacity available for a model's interaction. The input and generated output must fit the model's applicable limits.

Imagine asking an LLM to understand an entire repository with hundreds of files, logs and requirements.

If it exceeds the limit, the application may reject the request, remove older messages, summarize earlier conversation, or retrieve only selected files.

**Context compaction** reduces the amount of context, often by summarizing earlier information. It can preserve important decisions while reducing token usage, but some detail may be lost.

**Context engineering** is the process of managing the right information for a request: selecting, retrieving, organizing and prioritizing relevant content.

```mermaid
flowchart LR
    A["Large repository and documents"] --> B["Select relevant code, schema and requirements"]
    B --> C["Context within available token budget"]
    C --> D["LLM response"]
```

More context is not always better. Irrelevant information consumes capacity and may distract the model. Exceeding the context window does not erase learned knowledge or change model parameters.

**Retrieval** means finding relevant information from an available source and supplying it to the AI application.

### 4.3 Hallucination and error propagation

A **hallucination** occurs when AI generates unsupported or false information and presents it as factual.

For instance:

- It claims there is a `payment_status` column in our three-column orders table.
- It invents a PySpark function that does not exist.
- It claims it executed a query when no query was actually executed.

Why does this happen?

- The model may lack relevant information.
- It may have learned incomplete or incorrect patterns.
- It may combine valid patterns incorrectly.
- A likely next token does not necessarily represent a verified fact.

A model may hallucinate even when relevant context is available.

An incorrect early assumption may also influence later parts of a generated response. This is called **error propagation**.

```mermaid
flowchart TD
    A["Task: calculate recognized revenue"] --> B["Incorrect assumption: include all orders"]
    B --> C["SQL without status filter"]
    C --> D["Incorrect total"]
    D --> E["Explanation may justify the wrong result"]
```

A model can sometimes correct its own earlier mistakes, but we should not rely on this.

Not all incorrect output is a hallucination. A SQL query that uses valid columns but applies the wrong business rule is a logic error.

### 4.4 Grounding

**Grounding** means connecting an AI response to reliable, relevant evidence.

In a data engineering application, grounding may use:

- Actual table schemas and metadata.
- Agreed business rules.
- Authoritative technical documentation.
- Real query results or execution logs.

The model still uses its learned parameters. Grounding supplies evidence at inference time and does not require training the model again.

Grounding improves reliability, but it does not replace verification.

### Activity — verify the AI result

Consider this small synthetic dataset.

| order_id | status | amount |
|---|---|---:|
| O101 | Completed | 100 |
| O102 | Completed | 150 |
| O103 | Cancelled | 500 |
| O104 | Pending | 200 |

**Business rule:** Recognized revenue includes only completed orders.

| Metric | Expected value |
|---|---:|
| Total amount of all four orders | 950 |
| Recognized revenue (two completed orders) | **250** |

Here is an intentionally incorrect query:

```sql
SELECT SUM(amount) AS recognized_revenue
FROM orders;
```

This query is valid SQL, but it returns 950 instead of 250.

Paste this prompt:

```text
Review this SQL query using only the following evidence.

orders(order_id, status, amount):
O101, Completed, 100
O102, Completed, 150
O103, Cancelled, 500
O104, Pending, 200

Business rule: only Completed orders count as recognized revenue.

Query: SELECT SUM(amount) AS recognized_revenue FROM orders;

Calculate the current result and the expected result.
Explain the error and provide corrected SQL.
Do not run the query or access external tools.
```

**Expected result:** 950 is the wrong calculation. The corrected query must filter completed orders and produce 250.

**Verification** means independently checking the generated output against evidence. **Acceptance criteria** are the specific conditions that must be satisfied before accepting the result.

Here the acceptance criteria are:

- Use the correct table and columns.
- Apply the completed-order filter.
- Return exactly one revenue value.
- Return 250 for this dataset.

A successful SQL execution is not enough. A data engineer must also check whether the business logic is correct.

**Explain it back:** When we added real sample data and a business definition, did we update model parameters? Why does grounding still not guarantee correctness?

---

## 5. AI in Applications and Enterprise Workflows

### 5.1 Foundation models and adapting AI to different tasks

A **foundation model** is a model pre-trained on broad data that can be reused or adapted for a variety of tasks.

Instead of training a new LLM from scratch for every requirement, we can often use one foundation model with different instructions, context and tools.

```mermaid
flowchart TD
    F["Existing foundation model"] --> A["Coding assistant"]
    F --> B["Business analytics"]
    F --> C["Pipeline support agent"]
    C1["Code and requirements"] --> A
    C2["Schema and business data"] --> B
    C3["Job logs and operational tools"] --> C
```

| Application | What must we provide? |
|---|---|
| Code generation | Relevant code, target language and requirements. |
| Business analytics | Table metadata, business definitions and authorized data access. |
| Pipeline investigation | Logs, configuration and permitted operational tools. |

**Fine-tuning** is additional training of an existing model to improve its performance for a task or domain. It changes learned values, unlike simply providing more context.

For frequently changing data such as daily revenue or job execution logs, retrieving actual information during inference is usually better than trying to teach the model those changing values through training.

### 5.2 Model serving

**Model serving** means making a trained model available to applications for inference, commonly through an API endpoint (an address where the application can send a request and receive a result).

Example: classify customer reviews as positive, negative or neutral during a data pipeline.

```mermaid
flowchart LR
    A["PySpark application"] --> B["Model endpoint"]
    B --> C["Trained model performs inference"]
    C --> B
    B --> D["Sentiment result"]
    D --> E["Validate label and store result"]
```

The model does not need to be trained every time a new review arrives. The application sends input to the endpoint and receives an output.

A serving system manages model execution and may handle scaling, availability and monitoring. In production, the data engineer must account for permissions, rate limits, latency, cost and invalid responses.

Databricks provides Model Serving for deploying models and AI gateway capabilities for accessing hosted or external models. We will use these in later lessons.

### 5.3 Tool calling

A language model can generate code explaining how to retrieve a job log, but it cannot access the real log unless the application provides that ability.

A **tool** is an external operation available to an AI system, such as reading a file, querying a table or fetching job logs.

**Tool calling** allows the model to request an operation with particular inputs. The surrounding application validates and executes that request using authorized credentials, then returns the result to the model.

Example request:

> Why did yesterday's Databricks revenue pipeline fail?

```mermaid
sequenceDiagram
    participant U as User
    participant A as AI application and model
    participant T as Authorized tool
    participant D as Databricks
    U->>A: Investigate yesterday's failure
    A->>T: Request failed-run logs
    T->>D: Read job-run information
    D-->>T: Actual error log
    T-->>A: Return observed evidence
    A-->>U: Explain likely cause and next steps
```

The returned log becomes context for the next model operation.

A tool can be read-only (retrieve logs or read table records), or can perform a write action (edit code, create a pull request or trigger a job), if authorized.

A generated description of a tool call is not proof that an operation occurred. Verify the actual tool result.

### 5.4 AI assistants, agents and traditional automation

An **AI assistant** helps a user with a task. It may generate text, write code or use tools on the user's behalf.

An **AI agent** operates toward a goal and can decide its next actions based on the results of earlier actions. This is often called **agentic AI**.

Consider a ticket for a failed data pipeline.

| Traditional automation with an LLM | Agentic approach |
|---|---|
| A program retrieves a predefined log. | The agent decides which logs and files it needs. |
| A predefined step sends the log to an LLM. | The agent interprets the evidence and chooses how to investigate. |
| A fixed workflow uses the response to create a change. | The agent selects a fix, runs tests and reconsiders if tests fail. |
| The developer determines the workflow ahead of time. | The agent can adapt its actions within defined limits. |

```mermaid
flowchart TD
    G["Goal: investigate and fix a pipeline failure"] --> P["Plan the next action"]
    P --> A["Request a permitted tool action"]
    A --> O["Observe the result"]
    O --> D{"What should happen next?"}
    D -->|Need more evidence or different fix| P
    D -->|Approval needed| H["Request human approval"]
    H -->|Approved| P
    H -->|Denied| S["Stop and report"]
    D -->|Goal reached or limit exceeded| S
```

- **Plan:** A proposed way to achieve the goal.
- **Observation:** Evidence or result of the previous action.
- **Human-in-the-loop:** A person reviews or approves actions where required.
- **Guardrails:** Limits and controls that restrict what the system can do.

An agent may be started manually or automatically. A scheduled job, a trigger or tool access alone does not make a system agentic. The important difference is the ability to select and adapt subsequent actions.

**Use the right approach:** Skipping an ingestion task when there are zero new rows is a clear rule that ordinary code can implement. Investigating an unanticipated schema change, access failure or code defect is a better example of where an agent might help.

### Try it — optional operational activity

This fictional error is enough to practise investigation planning.

```text
A Databricks job daily_revenue failed.

Task: calculate_revenue
Error: UNRESOLVED_COLUMN: order_total
Available columns: order_id, status, amount

Explain the likely cause.
Propose a short investigation plan, listing which evidence or tools
would be needed and whether each action is read-only or modifies something.
Do not access Databricks, execute tools or change any file.
Do not assume amount and order_total have the same business meaning.
```

The response should explain that `order_total` was not found and propose inspecting the actual schema and code, confirming the correct business meaning, and testing the fix.

This activity demonstrates planning only. It does not execute the investigation.

### 5.5 Enterprise AI and governance

**Enterprise AI** integrates AI into company data, applications and processes while maintaining security, governance, reliability and operational control.

An organization may have three people using the same underlying LLM:

| User | Example authorized information |
|---|---|
| Data Engineer | Job logs and pipeline code. |
| Sales Analyst | Authorized Gold sales data. |
| HR Manager | Authorized employee data. |

The model's capabilities do not determine who is permitted to access this information.

- **Authentication:** Establishes who the user or service is.
- **Authorization:** Determines which operations or information that identity is permitted to access.
- **Data governance:** Establishes the rules and controls governing access, use and management of data.
- **Least privilege:** Allow only the minimum access required for a responsibility.
- **Audit:** Record actions and relevant outcomes so they can be reviewed.

```mermaid
flowchart TD
    U["Employee request"] --> ID["Identify user or authorized service"]
    ID --> Auth{"Permission to access requested resource?"}
    Auth -->|No| Deny["Deny access"]
    Auth -->|Yes| Data["Retrieve only permitted and relevant information"]
    Data --> AI["AI model processes authorized context"]
    AI --> Out["Return result"]
    AI --> Action{"Requested a change?"}
    Action -->|Yes| Check["Check tool permissions and required approvals"]
    Check -->|Allowed| Exec["Execute and audit"]
    Check -->|Denied| Deny
```

**A prompt is not a security boundary.** Do not supply unauthorized salary data to an LLM and rely on a prompt telling it not to disclose the data. Access restrictions must be enforced by the application and data services before the restricted data is supplied.

Similarly, a request to modify production pipelines should be governed by write permissions, validation, audit and applicable approval mechanisms.

**Explain it back:** How is an agent different from a fixed Python workflow that calls an LLM? Where should access permissions be enforced?

---

## 6. Databricks Genie — From a Language Model to Business Data

### 6.1 Why use AI integrated with Databricks?

A language model may know how to write SQL or PySpark, but that does not mean it knows our company's current data, schema or business rules.

A general-purpose AI application can also work with enterprise data if given relevant, authorized integrations. Databricks brings AI into the environment where many of our data engineering assets, metadata, execution tools and permissions already exist.

```mermaid
flowchart LR
    U["Data engineer request"] --> App["Genie Code"]
    App <--> Model["Language model"]
    App <--> Metadata["Authorized Unity Catalog metadata"]
    App <--> Workspace["Workspace context and permitted tools"]
    Workspace <--> Compute["Query or code execution"]
    App --> R["Answer, code or observed result"]
```

Unity Catalog metadata can help the system find appropriate table names, column names and descriptions. The business definition still needs to be supplied or verified.

The Genie family includes different AI experiences:

| Experience | Main purpose | Example |
|---|---|---|
| **Genie Code** | AI-assisted development and technical work inside Databricks. | Generate transformations, explain code, diagnose errors and work with pipelines. |
| **Genie Agents** (formerly Genie Spaces) | Natural-language analytics over a selected business data domain with curated datasets, definitions and examples. | Ask for sales revenue by product category. |
| **Genie One** (formerly Databricks One) | A simplified business-user entry point to authorized data, dashboards and AI experiences. | Explore data and ask business questions without navigating technical workspace components. |

We will focus on Genie Code today. The other capabilities will have their own practical lessons. Product features, names and availability may vary by workspace and rollout.

### 6.2 Prepare the sample table

Use a Databricks learning workspace, not a production catalog.

Open a **Python notebook**, attach available compute and identify an existing Unity Catalog catalog in which you can create a schema and table.

Execute once. Replace the example catalog and schema with an authorized catalog and a unique personal exercise schema. Use simple SQL identifiers (letters, digits and underscores; beginning with a letter or underscore).

```python
# Select an existing catalog and a unique exercise schema.
CATALOG = "workspace"       # Replace with your actual catalog name.
SCHEMA = "tg117_ai_l01_sp"  # Choose your own unique exercise schema.

schema = f"`{CATALOG}`.`{SCHEMA}`"
table = f"{schema}.`orders`"

# Create the schema if needed.
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {schema}")

# Create a small Delta table and document its business definition.
# An existing table is not overwritten.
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

# Print the qualified table name and verify the four sample rows.
print(f"Exercise table: {table}")
spark.sql(f"SELECT * FROM {table} ORDER BY order_id").show()
```

Expected output:

| order_id | status | amount |
|---|---|---:|
| O101 | Completed | 100.00 |
| O102 | Completed | 150.00 |
| O103 | Cancelled | 500.00 |
| O104 | Pending | 200.00 |

Open the table in Catalog Explorer and verify its description:

> Synthetic Lesson 1 data. Recognized revenue is the sum of amount for Completed orders only. One row per order.

**Metadata** is information describing the data. Here, the table description gives our AI system a business rule it can use when generating a query.

If the table already exists with different data or metadata, choose a fresh personal exercise schema. Do not overwrite existing data. If CREATE SCHEMA is not permitted but you already have an authorized personal schema, select that schema, comment out the CREATE SCHEMA line and use a unique table name in the setup and subsequent prompts and queries.

### 6.3 Activity — ask Genie Code to use the real table

Open Genie Code from the notebook's upper-right area. In its settings (More → Settings → Actions, if shown), choose **Ask first** as the approval mode if available, and review any always-allow exceptions. Approve only clearly identified read-only actions for this exercise.

In a fresh Genie Code chat, replace the table placeholder below with the actual fully qualified table name printed by the setup. You may also select the table using an `@` reference if your interface offers that option.

**Prompt A — inspect the business context**

```text
Work only with this synthetic exercise table:
<catalog>.<schema>.orders

Inspect its actual schema and table description.
What does recognized revenue mean for this table?

Draft a single read-only SQL query for recognized revenue.
Use the actual metadata. If the definition is missing, ask me.
Do not execute the calculation yet or modify anything.
```

Expected observations:

- The system may retrieve the actual schema and metadata using its workspace context or tools.
- The required calculation includes only `Completed` orders.
- The generated query should use the actual table name.

If the metadata is not retrieved automatically, request it explicitly. Alternatively, supply the verified table description from Catalog Explorer. In the latter case, the description is manually provided context, not an automated tool result.

Review the draft query before continuing.

**Prompt B — execute the reviewed query**

```text
Execute the reviewed read-only SELECT query for recognized revenue
using only the synthetic exercise table, if execution is available.
Return the actual result and the SQL used.

If you cannot execute it, say so and provide the query.
Do not modify any table, file, notebook or job.
```

Approve only the clearly identified read-only operation on the exercise table.

If code execution is unavailable, manually run this reference SQL in a notebook SQL cell, replacing the placeholder with your actual table name (or use `spark.sql` from Python).

```sql
SELECT SUM(amount) AS recognized_revenue
FROM <catalog>.<schema>.orders
WHERE status = 'Completed';
```

| recognized_revenue |
|---:|
| **250.00** |

The value 250 is the independently computed expected answer from Section 4.4.

The query engine calculates the result from data. The LLM does not need to guess the amount or be trained on the four order records.

If Genie Code or compute is unavailable due to workspace settings or quotas, you can still study the table metadata and reference query. Automatic retrieval and live execution would remain unpractised.

### 6.4 Connect the AI concepts to the activity

| AI concept | Where did we observe it? |
|---|---|
| LLM and inference | The system interpreted the request and generated SQL. |
| Context | The table name, schema and business rule were used. |
| Grounding | The query was based on verified metadata; the actual result came from SQL execution. |
| Tool calling | If tools were used, the application requested metadata or SQL execution and received the results. |
| Enterprise governance | Actions depended on the available permissions and approved tools. |
| Verification | The returned value was checked against our independent calculation. |

**What changed compared with the general-purpose AI activity?**

Earlier, we manually supplied a schema, a business definition and four records. With Genie Code, an integrated AI application can retrieve relevant authorized workspace information and use permitted execution capabilities.

The advantage is not that the underlying model has magically learned all our business data. The advantage is the combination of a model with appropriate context, tools, governance and actual data.

---

## 7. Check Your Understanding

### Quick classroom recap

Discuss two or three of these during the recap, then complete the remainder independently. Explain them without repeating memorized definitions:

1. How does training turn example data into learned parameters?
2. Why can the same trained model generate different answers without retraining?
3. Why does an LLM need business context to answer a question about yesterday's revenue?
4. What makes an agent different from a fixed automated workflow?
5. Why is Genie Code useful even if a general-purpose AI application uses an equally capable LLM?

### Additional practice — explain the concepts in your own words

Use these questions after the session. Give a short explanation and, wherever possible, an example from data engineering.

| Topic | Question |
|---|---|
| AI and ML | Why is a SQL aggregation not automatically AI, while delivery-delay prediction may use ML? |
| LLM | What is a language model? Why is it called large? |
| Training data and patterns | How can an LLM generate a SQL statement that it has never seen in exactly the same form? |
| Parameters | What are weights and biases? Does a seven-billion-parameter model store seven billion facts? |
| Training and loss | How can a model improve after predicting the wrong next token in a training example? |
| Inference | After two hours of correcting AI-generated SQL in a chat, has the underlying model necessarily been trained again? |
| Tokens and generation | Why can a wrong assumption in an early paragraph affect later paragraphs? |
| Attention | What is the difference between having information in context and using relationships within that information? |
| Sampling and temperature | What changes when we increase temperature? Why might the response differ? |
| Context window | What could happen if a complete repository is larger than the available context capacity? |
| Prompt engineering | What information would you provide before asking an LLM for incremental ingestion code? |
| Hallucination and grounding | Why can an LLM invent a column? How would you improve and verify its answer? |
| Foundation model | Do we need separate models for SQL generation, review classification and pipeline support? |
| Model serving | How could a PySpark job use an already-trained model for review classification? |
| Tool calling | How could an AI application get actual Databricks job logs without a user copying them into chat? |
| Agents | Why does automatic scheduling alone not make a job an AI agent? |
| Enterprise AI | Why should a sales analyst's unauthorized salary data never be passed to the model? |
| Genie Code | What does an integrated AI application add beyond a language model? |

### Review — the key ideas

- **Training** changes numerical model parameters using examples and a loss-based learning process.
- **Inference** uses a trained model and available context to produce an output. New prompts normally do not retrain the model.
- **Next-token generation** repeatedly predicts and selects tokens. Attention helps process relationships, while sampling and temperature influence output selection.
- **Prompt and context engineering** improve the information and instructions the model receives.
- **Grounding and verification** help ensure that answers are supported by evidence, instead of accepting plausible text as fact.
- **Foundation models and model serving** allow applications to reuse trained models.
- **Tools and agents** enable AI-assisted operations and adaptable workflows.
- **Enterprise governance** controls access and actions independently of model behaviour.
- **Databricks Genie** combines AI with relevant workspace information and capabilities to support data engineering and analytics.

```mermaid
flowchart TD
    A["Learn: training data, loss and parameters"] --> B["Generate: inference, tokens and context"]
    B --> C["Improve: prompts, grounding and verification"]
    C --> D["Integrate: foundation models, serving and tools"]
    D --> E["Operate: agents, permissions and governance"]
    E --> F["Apply: Databricks Genie"]
```

---

## Further reading

Databricks official documentation:

- [Databricks Free Edition and availability](https://docs.databricks.com/aws/en/getting-started/free-edition)
- [Genie Code capabilities](https://docs.databricks.com/aws/en/genie-code/features-capabilities)
- [Genie Code navigation and action approval settings](https://docs.databricks.com/aws/en/genie-code/navigate-genie-code)
- [Genie Agents](https://docs.databricks.com/aws/en/genie-agents/)
- [Genie One](https://docs.databricks.com/aws/en/genie-one/)
- [Model Serving](https://docs.databricks.com/aws/en/machine-learning/model-serving)
- [Delta table creation syntax](https://docs.databricks.com/aws/en/sql/language-manual/sql-ref-syntax-ddl-create-table-using)
