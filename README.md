# Perfume Guide — Find Me a Perfume

A natural-language, retrieval-augmented (RAG) fragrance recommendation system built for McGill MMA INSY 669/670.

## Problem

E-commerce fragrance retailers suffer from high bounce rates and low conversion rates because keyword filters cannot capture subjective consumer preferences (e.g., *"something fresh and woody for summer, but not too strong"* or *"something similar to Bleu de Chanel but sweeter and better suited for winter"*). This gap leads to choice paralysis, abandoned carts, and lost sales.

## Proposed System

A retrieval-augmented fragrance recommendation system that accepts a user's natural-language query, processes unstructured product descriptions and user reviews using text analytics, retrieves the best-matching perfumes, and explains why each recommendation fits the user's preferences with supporting evidence from the data.

## Data Sources

- Publicly available perfume datasets from **FragDB** and **Parfumo**
- Additional product descriptions, fragrance notes, fragrance families, and user reviews gathered from **Fragrantica** and **Sephora** (e.g., via BeautifulSoup and Selenium)

## Planned Experiments

We will compare and evaluate three retrieval approaches across diverse natural-language queries:

1. **Keyword-based retrieval**
2. **Embedding-based semantic retrieval**
3. **Hybrid retrieval**

## Environment Setup

This project uses the shared Python 3.13 virtual environment from the parent `INSY699:670` course folder (`../.venv`), configured automatically in [.vscode/settings.json](.vscode/settings.json).

To activate it in your terminal:

```bash
source ../.venv/bin/activate
```

To verify the interpreter:

```bash
../.venv/bin/python --version
```
