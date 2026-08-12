# LLM Coursework: Quantization, Self-Explanations, and Text-to-SQL Agents

Coursework for a graduate Large Language Models course, covering two areas: (1) model quantization, QLoRA fine-tuning, and LLM self-explanation methods, and (2) three progressively more sophisticated Text-to-SQL pipelines — direct prompting, a difficulty-routed reasoning graph, and a ReAct tool-using agent — evaluated on the BIRD benchmark.

**Course:** Large Language Models, Spring 2025
**Author:** Babak Hosseini Mohtasham

---

## Overview

This repository contains two related assignments exploring practical LLM engineering: making models smaller and cheaper to run without retraining them from scratch, understanding whether LLMs can meaningfully explain their own predictions, and building increasingly capable natural-language-to-SQL systems using structured reasoning and tool use.

**Part 1 — Quantization and Self-Explanations** (`CA4_Part1_Quantization_Self_Explanations.ipynb`)

1. Demonstrate the mechanics and precision loss of 4-bit and 8-bit numerical quantization on a simple function.
2. Load and compare a language model in full precision versus 4-bit quantized mode (via `bitsandbytes`), examining differences in memory footprint, layer structure, and generation output.
3. Fine-tune `google/gemma-3-1b-pt` on a text-to-SQL dataset using QLoRA (4-bit base model + LoRA adapters) with Hugging Face TRL's `SFTTrainer`, and qualitatively evaluate the fine-tuned model against the base model.
4. Implement and compare two LLM self-explanation strategies — Explanation-to-Prediction (E-P) and Prediction-to-Explanation (P-E) — on a sentiment analysis task, following the self-explanation literature, and analyze which strategy produces explanations more aligned with human judgment.

**Part 2 — Text-to-SQL Pipelines** (`CA4_Part2_Text_to_SQL.ipynb`)

1. Build a baseline pipeline that directly prompts an LLM (Gemini) to generate SQL from a question and database schema.
2. Build a routing pipeline (using LangGraph) that first classifies question difficulty, then either generates SQL directly or first extracts a relevant schema/join path before generating SQL — an explicit chain-of-thought-style decomposition for harder questions.
3. Build a ReAct agent (implemented from scratch on LangGraph, without a prebuilt agent abstraction) that can inspect table samples, look up column descriptions, and execute SQL against the database before committing to a final query.
4. Evaluate all three pipelines against the official BIRD benchmark evaluation script, using execution accuracy broken down by question difficulty.

## Repository Structure

| File / Folder | Description |
|---|---|
| [`CA4_Part1_Quantization_Self_Explanations.ipynb`](./CA4_Part1_Quantization_Self_Explanations.ipynb) | Quantization experiments, QLoRA fine-tuning of Gemma-3-1B, and the self-explanation comparison |
| [`CA4_Part2_Text_to_SQL.ipynb`](./CA4_Part2_Text_to_SQL.ipynb) | Baseline, router-graph, and ReAct-agent Text-to-SQL pipelines, with BIRD evaluation |
| [`text2sql.ipynb`](./text2sql.ipynb) | Supporting/exploratory notebook for the Text-to-SQL task |
| [`bird_loader.py`](./bird_loader.py) | Loads BIRD-format schemas, table samples, and column descriptions from the SQLite databases |
| [`db_manager.py`](./db_manager.py) | Utility for connecting to and querying the BIRD SQLite databases (used by the ReAct agent's tools) |
| [`method_run.py`](./method_run.py) | Shared harness that runs any pipeline over the dataset and writes predictions in the BIRD submission format |
| [`evaluation.py`](./evaluation.py), [`evaluation/`](./evaluation) | The official BIRD execution-accuracy evaluation scripts |
| [`data/`](./data), [`nano-data/`](./nano-data) | BIRD-format dataset splits (18 dev questions across simple/moderate/challenging difficulty) and their associated SQLite databases |
| [`requirements.txt`](./requirements.txt) | Python dependencies for the Text-to-SQL pipelines |

## Key Results

**Quantization.** 4-bit quantization reduced the compared model's footprint by roughly 85% (from ~1.3 GB to ~200 MB) with visibly coherent, though not identical, generation output relative to the full-precision model; loading with `BitsAndBytesConfig` using NF4 quantization produced generations indistinguishable from the unquantized baseline in the cases tested.

**QLoRA fine-tuning.** Fine-tuning `gemma-3-1b-pt` with a rank-16 LoRA adapter on a synthetic text-to-SQL dataset visibly improved output formatting — the base model's completions mixed SQL with extraneous text and repetition, while the fine-tuned model produced cleaner, more directly usable SQL queries.

**Self-explanations.** Both E-P and P-E approaches produced explanations broadly consistent with human judgment on the sentiment examples tested, with occasional formatting or salience-weighting inconsistencies (e.g., assigning non-trivial scores to neutral words); the comparative analysis in the notebook discusses these cases directly against the author's own human-judged salience ratings.

**Text-to-SQL pipelines (BIRD execution accuracy, 18-question dev subset):**

| Difficulty | Baseline | Router (chain-of-thought) | ReAct Agent |
|---|---|---|---|
| Simple | 66.7% | 66.7% | 66.7% |
| Moderate | 100.0% | 100.0% | 100.0% |
| Challenging | 83.3% | 83.3% | 83.3% |
| **Overall** | **83.3%** | **83.3%** | **83.3%** |

All three pipelines achieved identical accuracy on this small 18-question evaluation set. Given the dataset's size, this is most plausibly a ceiling/sample-size effect — the underlying LLM (Gemini) already solves most of these particular questions correctly with direct prompting, leaving little room for the added reasoning structure or tool use to show a measurable difference. A larger evaluation set (the full BIRD dev set has 1,534 questions) would be needed to draw a confident conclusion about whether routing or agentic tool use meaningfully improves Text-to-SQL accuracy over direct prompting.

## Reproducing the Results

Both notebooks were developed for Google Colab and require API access to external LLM providers.

**Part 1:**
1. Open [`CA4_Part1_Quantization_Self_Explanations.ipynb`](./CA4_Part1_Quantization_Self_Explanations.ipynb).
2. Requires a Hugging Face account/token (for `gemma-3-1b-pt`, a gated model) and an OpenRouter API key (for the self-explanation section).
3. A GPU runtime is required for the quantization and fine-tuning sections.

**Part 2:**
1. Install dependencies: `pip install -r requirements.txt`.
2. Requires a Gemini API key, set via a `.env` file (loaded with `python-dotenv`).
3. Run [`CA4_Part2_Text_to_SQL.ipynb`](./CA4_Part2_Text_to_SQL.ipynb) top to bottom; each pipeline's "Run and Evaluate" cell calls `run_method`, which executes the pipeline over `data/dataset.json` and scores the output against `data/dev_databases` using the official BIRD evaluation script.
4. Expect roughly 5–20 minutes of runtime per pipeline (see per-section estimates in the notebook), governed mainly by LLM API latency and rate limits.

## Notes on Scope

- This repository originates as coursework: the notebooks retain their original assignment structure, task descriptions, and point allocations, and reflect a fixed assignment specification rather than an independently scoped project.
- The Text-to-SQL evaluation set (18 questions) is a small subset of the full BIRD dev set, chosen to keep LLM API costs and runtime manageable; reported accuracies should be read as indicative rather than benchmark-scale results.
- The ReAct agent is implemented directly on LangGraph primitives rather than using a prebuilt agent abstraction, per the assignment's constraints.
