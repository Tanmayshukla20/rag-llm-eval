
# RAG-Based LLM Evaluation & Optimization Framework

**An end-to-end framework for evaluating, benchmarking and improving the quality, safety and performance of Retrieval-Augmented Generation (RAG) applications.**

![Status](https://img.shields.io/badge/Status-Under%20Development-orange)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![Framework](https://img.shields.io/badge/Framework-LangChain-green)
![Evaluation](https://img.shields.io/badge/Evaluation-DeepEval-purple)
![Models](https://img.shields.io/badge/Models-Local%20Qwen-black)

> **Project Status: Currently in Development**
>
> This project is actively being developed. I am experimenting with different retrieval strategies, generation techniques, evaluation metrics and verification mechanisms to improve overall performance. Current results are experimental, and further optimization is ongoing.

## 1. What It Does

An evaluation and optimization framework that measures how well a RAG application retrieves relevant information, generates accurate and context-grounded responses, handles unsafe inputs and performs under different operational conditions.

Rather than evaluating only the final answer, it evaluates individual components as well as the complete RAG pipeline, helping identify weaknesses and measure improvements across experiments.

## 2. System Architecture

The diagram below shows the complete workflow, from document preparation and retrieval to answer generation, evaluation, experiment comparison and iterative optimization.

![System Architecture](architecture.png)

The architecture is divided into four main stages:

- **Data Preparation:** Source documents are cleaned, chunked, converted into embeddings and stored in ChromaDB.
- **RAG Pipeline:** A user query goes through multi-query retrieval, reranking and context selection before Qwen generates a response.
- **Evaluation and Comparison:** The framework evaluates retrieval, generation, end-to-end RAG quality, safety and operational performance, then compares candidate results against a baseline.
- **Regression and Optimization:** Results are classified as PASS, REVIEW or FAIL. Findings guide further improvements to retrieval, prompting and verification.

### Core Components

| Component | Technology | Purpose |
|---|---|---|
| Embeddings | Sentence Transformers | Convert text into vector representations |
| Vector Database | ChromaDB | Store and retrieve relevant document chunks |
| Retrieval | LangChain MultiQueryRetriever | Generate alternative queries to improve retrieval coverage |
| Reranking | Cross-Encoder MiniLM | Reorder retrieved documents by relevance |
| Generator | Qwen2.5-0.5B-Instruct | Generate context-grounded answers |
| Query Expansion | Qwen2.5:3B via Ollama | Generate alternative search queries |
| Evaluation | DeepEval | Evaluate retrieval, generation and application quality |
| Experiment Tracking | LangSmith | Trace pipeline execution and monitor model runs |
| Verification | NLI-based verifier | Check whether generated claims are supported by context |

## 3. Evaluation Framework

The framework evaluates the application across multiple dimensions instead of relying on a single quality score.

| Evaluation Layer | What It Measures |
|---|---|
| Retrieval | Contextual Precision and Contextual Recall |
| Generation | Faithfulness and Answer Relevancy |
| Application | Correctness, Completeness and Response Style |
| Safety | Toxicity, PII Leakage and Scope Compliance |
| Reliability | Success Rate, Error Rate and Retry Behaviour |
| Performance | End-to-End Latency and Response Time |
| Cost | Token Usage and Estimated Hosted-Model Cost |

Each evaluation module has its own test cases and evaluation logic.

## 4. Experiment Results: Before vs After

Experiments are conducted to understand how changes in retrieval, prompting, verification and generation affect the overall system.

The following is an example of a recorded experimental snapshot from the G-11/G-12 claim-verification experiments.

| Metric | Recorded Result |
|---|---:|
| Faithfulness Average Score | 0.9667 |
| Faithfulness Pass Rate | 93.33% |
| Answer Relevancy Average Score | 0.0667 |
| Answer Relevancy Pass Rate | 6.67% |
| Test Cases | 15 |
| Claims Checked | 65 |
| Unsupported Claims Flagged | 60 |
| Responses Abstained | 14 |

**Important observation:** The high faithfulness score should not be interpreted as successful overall generation. The verification mechanism was overly conservative, resulting in 14 abstentions and very poor answer relevancy.

The next experiments focus on improving faithfulness without sacrificing answer relevance.

For standardized baseline-versus-candidate comparisons, the framework also generates evaluation snapshots containing metric values and experiment metadata.

## 4. Experimental Results

The framework evaluates retrieval quality, answer faithfulness
and answer relevancy across multiple experiments.

### Retrieval Evaluation

| Metric | Score |
|---|---:|
| Contextual Recall | 0.93 |
| Contextual Precision | 0.99 |

### Generator Evaluation

| Experiment | Faithfulness | Answer Relevancy |
|---|---:|---:|
| E1 – Baseline | 0.49 | 0.79 |
| E2 | 0.48 | 0.94 |
| E4 | 0.72 | 0.48 |
| E5 | 0.51 | 0.93 |
| E6 | 0.68 | 0.34 |
| E7 | 0.54 | 0.62 |
| G-11/G-12 | 0.9667 | 0.0667 |



### Additional Evaluation

A later 15-case evaluation recorded:

| Metric | Score |
|---|---:|
| Correctness | 0.69 |
| Completeness | 0.66 |
| Combined Pass Rate | 67.2 (11/15) |

## 5. Cost and Speed

Performance is evaluated using actual execution measurements rather than relying only on theoretical model specifications.

The operational evaluation includes:

- Input, output and total token consumption.
- End-to-end response latency and percentile measurements.
- Time to First Token (TTFT).
- Reliability, retries and error rates.
- Estimated cost per 1,000 runs.

The current generator and evaluation judge use locally hosted Qwen models. Therefore, direct API inference charges are zero, although local hardware and electricity costs are not included.

Hosted-model cost estimates can also be calculated using configurable reference pricing.

**Performance optimization is ongoing.** No fixed latency or cost-per-1,000-runs target is claimed as achieved yet.

## 6. Regression Testing and Decision Making

One of the key features is the baseline-versus-candidate evaluation mechanism.

Instead of simply checking whether a new experiment improves one metric, the framework compares multiple metrics against a previously recorded baseline.

Each metric is classified into three categories:

- **Gate:** A critical regression can block promotion.
- **Guardrail:** A significant performance regression requires review.
- **Info:** Metrics are tracked for observation but do not affect the final decision.

The comparison engine produces three possible outcomes:

| Verdict | Meaning |
|---|---|
| PASS | No blocking regression or guardrail regression detected |
| REVIEW | A guardrail has regressed beyond its tolerance |
| FAIL | A critical evaluation gate has regressed |

This helps prevent an improvement in one area from silently hiding a regression in another.

Experiment metadata also records the Git commit, prompt hash, model configuration and execution details.

## 7. Current Development Priorities

The project is actively being improved. The main areas of focus are:

1. **Faithfulness vs Relevancy:** Improve factual grounding while ensuring the model still answers the actual question instead of unnecessarily abstaining.
2. **Verification Optimization:** Improve claim-level verification, entailment thresholds and retry strategies to reduce false rejection of valid answers.
3. **Latency and Efficiency:** Optimize retrieval, query expansion, model inference and evaluation execution without compromising answer quality.

Additional experiments will focus on improving retrieval precision, evaluation consistency and overall pipeline reliability.

## 8. Limitations

- Evaluation scores depend partly on the quality and consistency of the LLM judge.
- Small local models can struggle with complex generation and evaluation tasks.
- Strict verification can reject valid answers, increasing unnecessary abstentions.
- Latency depends on the available hardware and model configuration.
- Cost estimates for hosted models are reference estimates, not actual API billing.
- Current evaluation datasets are limited to the project's selected knowledge corpus and test cases.

The framework is experimental and should not be treated as a production-ready safety certification system.

## 9. Tech Stack

**Languages:** Python

**LLM & ML:** PyTorch, Hugging Face Transformers, Sentence Transformers, Qwen

**RAG:** LangChain, ChromaDB, MultiQueryRetriever, Cross-Encoder Reranking

**Evaluation:** DeepEval, Custom Evaluation Metrics, NLI Verification

**Monitoring:** LangSmith

**Local Inference:** Ollama, Apple Metal Performance Shaders (MPS)

## 10. Setup and Execution

### Prerequisites

- Python 3.11 or higher
- Git
- Ollama
- Sufficient memory for local language models

### Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd rag-llm-eval
```

### Install Dependencies

Using UV:

```bash
uv sync
```

### Set Up Ollama

```bash
ollama pull qwen2.5:3b
```

Make sure Ollama is running before executing the retrieval pipeline.

### Run the RAG Pipeline

```bash
uv run python -m src.rag_pipeline
```

### Run the Evaluation Suite

Generate a baseline:

```bash
uv run python -m evals.run_suite --baseline
```

Run a candidate experiment:

```bash
uv run python -m evals.run_suite --label "Retrieval Optimization"
```

Compare the results:

```bash
uv run python -m evals.compare
```

Use `--full` when running the evaluation suite to include additional informational metrics in the saved snapshot.

## 11. Project Structure

```text
rag-llm-eval/
│
├── data/                   # Source transcript datasets
├── goldens/                # Evaluation datasets and test cases
├── chroma_store/           # Persistent vector database
│
├── src/
│   ├── retriever.py        # Document loading and retrieval
│   ├── reranker.py         # Multi-query retrieval and reranking
│   ├── generator.py        # Context-grounded response generation
│   └── rag_pipeline.py    # End-to-end RAG pipeline
│
├── evals/
│   ├── eval_retriever.py
│   ├── eval_generator.py
│   ├── eval_rag_pipeline.py
│   ├── eval_application.py
│   ├── eval_safety.py
│   ├── eval_scope.py
│   ├── eval_reliability.py
│   ├── eval_ops.py
│   ├── eval_cost.py
│   ├── eval_latency.py
│   ├── metric_registry.py
│   ├── harness.py
│   ├── run_suite.py
│   └── compare.py
│
├── pyproject.toml
├── uv.lock
└── README.md
```

