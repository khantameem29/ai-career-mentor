# Evaluation results

Embedding model: `sentence-transformers/all-MiniLM-L6-v2`

## Role matching (semantic retrieval)

**Top-1 accuracy: 91%** · Top-2 accuracy: 100% · 22 paraphrased queries · 14 ms per query

| Query | Expected | Predicted | |
|---|---|---|---|
| someone who builds chatbots on top of GPT | ai-engineer | ai-engineer | ✅ |
| prompt engineer building RAG systems | ai-engineer | ai-engineer | ✅ |
| developer building AI agents with tool calling | ai-engineer | ai-engineer | ✅ |
| LLM application developer | ai-engineer | ai-engineer | ✅ |
| server side developer writing APIs | backend-engineer | backend-engineer | ✅ |
| microservices engineer using Go and Kafka | backend-engineer | backend-engineer | ✅ |
| Java Spring developer | backend-engineer | backend-engineer | ✅ |
| train neural networks for image recognition | ml-engineer | ml-engineer | ✅ |
| deploy and monitor machine learning models in production | ml-engineer | ml-engineer | ✅ |
| deep learning researcher | ml-engineer | ml-engineer | ✅ |
| analyse A/B tests and build dashboards for business teams | data-scientist | data-scientist | ✅ |
| statistician who predicts customer churn | data-scientist | data-scientist | ✅ |
| build apps end to end with React and Node | full-stack-developer | frontend-developer | ❌ |
| MERN stack engineer | full-stack-developer | full-stack-developer | ✅ |
| UI engineer focused on accessibility and CSS | frontend-developer | frontend-developer | ✅ |
| convert Figma designs into responsive web pages | frontend-developer | frontend-developer | ✅ |
| manage Kubernetes clusters and CI/CD pipelines | devops-engineer | devops-engineer | ✅ |
| infrastructure as code with Terraform on AWS | devops-engineer | devops-engineer | ✅ |
| on-call reliability engineer | devops-engineer | backend-engineer | ❌ |
| build batch pipelines with Spark and Airflow | data-engineer | data-engineer | ✅ |
| data warehouse developer using dbt and Snowflake | data-engineer | data-engineer | ✅ |
| streaming data engineer working with Kafka | data-engineer | data-engineer | ✅ |

## Skill extraction (offline keyword extractor)

**Precision 100% · Recall 100% · F1 1.00** on 6 labelled profiles

| Profile | False positives | Missed |
|---|---|---|
| Software engineer intern. Built Go microservices with REST A… | — | — |
| Built a RAG chatbot using LangChain, a FAISS vector store an… | — | — |
| Frontend developer: React, Next.js, TypeScript, Tailwind, HT… | — | — |
| Data analyst. Daily SQL in BigQuery, Pandas and NumPy for an… | — | — |
| DevOps: Linux administration, bash scripts, Kubernetes (k8s)… | — | — |
| Fine-tuned a BERT model with LoRA in PyTorch for NLP classif… | — | — |
