# AI Engineer

## Overview
Also known as: GenAI Engineer, LLM Engineer, Generative AI Developer, Applied AI Engineer, AI Application Developer.

AI Engineers build products on top of large language models. The work is less about training models from scratch and more about connecting LLMs to real data, tools and users: retrieval pipelines, agents, prompt design, evaluation and shipping it all behind a reliable API. Strong software engineering matters as much as ML knowledge.

## Core Skills
- **Python** — the default language for LLM tooling, data handling and APIs.
- **LLMs** — how models behave, context windows, tokens, temperature, cost and latency trade-offs.
- **Prompt Engineering** — structured prompts, few-shot examples, output schemas and guardrails.
- **RAG** — chunking, retrieval, re-ranking and grounding answers in your own data.
- **Embeddings** — turning text into vectors and measuring semantic similarity.
- **Vector Databases** — FAISS, pgvector, Chroma or Pinecone for similarity search at scale.
- **LangChain** — composing models, retrievers and tools into pipelines.
- **REST APIs** — exposing AI features to frontends and other services.
- **Git** — version control and collaboration.

## Nice-to-have Skills
- **LangGraph** — stateful, multi-step agent workflows with branching and retries.
- **AI Agents** — tool calling, planning loops and multi-agent coordination.
- **LLM Evaluation** — measuring answer quality, faithfulness and regressions.
- **FastAPI** — fast, typed Python APIs for model-backed services.
- **Docker** — packaging AI services for reproducible deployment.
- **Hugging Face** — open models, tokenizers and embedding models.
- **Fine-tuning** — adapting open models with LoRA when prompting is not enough.
- **Machine Learning** — fundamentals that help you reason about model behaviour.
- **SQL** — querying the structured data your AI features depend on.
- **AWS** — hosting, storage and managed AI services.

## What the Job Looks Like
- Design and build RAG pipelines over company documents.
- Build agents that call internal APIs and databases.
- Write evaluation sets and track quality across prompt and model changes.
- Optimise latency and cost (caching, smaller models, batching).
- Ship AI features behind production APIs with monitoring.

## Interview Focus
- Explain RAG end to end: chunking, embeddings, retrieval, generation, and how you reduce hallucination.
- Agents vs. chains: when each fits, and how tool calling works.
- How you evaluate an LLM feature and catch regressions.
- Fine-tuning vs. RAG vs. prompting: trade-offs.
- Python coding and one system design question (e.g. design a document Q&A service).

## Portfolio Project Ideas
- **Document Q&A with citations** — RAG over a document set with source citations and an evaluation script. Skills: RAG, Embeddings, Vector Databases, LLM Evaluation
- **Tool-using agent** — an agent that answers questions by calling a SQL database and a web API. Skills: AI Agents, LangGraph, SQL
- **AI microservice** — a FastAPI service wrapping an LLM feature, containerised with Docker. Skills: FastAPI, Docker, REST APIs
