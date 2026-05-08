# Attention Head Surgery EPI

**Public paper scaffold. Release status: scaffolded. License posture requires human review.**

This repository is Francisco Abner Rivera's public paper scaffold for exploring whether attention-head intervention can reduce energy per useful output.

The work belongs to the Franzabner public technical brand and connects to the Energy Per Intelligence research lane. It is a research direction and paper scaffold, not a released method, validated benchmark, model release, dataset release, Hugging Face artifact, deployment, client result, or production surgery workflow.

## Current Status

| Item | Status |
|---|---|
| Public posture | Paper scaffold |
| Release status | Scaffolded |
| Method status | Not released |
| Benchmark status | Not validated |
| Result status | No evaluated results released |
| Model status | No model weights released |
| Dataset status | No dataset released |
| Hugging Face status | No model, dataset, or Space created by this repo |
| License posture | Existing license files are unchanged; human review required before any license change or external reliance |

## Research Direction

Attention heads are parallel computation paths inside a transformer. This scaffold asks whether removing or disabling selected heads can reduce energy per useful output, or whether the remaining heads compensate in a way that erases the energy benefit.

The public research question is:

> Can attention-head intervention improve Energy Per Intelligence without relying on accuracy-only pruning claims?

This repository may describe hypotheses, planned measurement structure, and public-safe paper organization. It does not claim that a threshold has been found, that compensation has been measured, or that an intervention workflow is ready for use.

## Planned Public Method

The intended review path is:

1. Define a public-safe research question.
2. Keep model, dataset, and measurement choices under human review.
3. Use public-safe EPI tooling only after the measurement plan is approved.
4. Record limitations before any benchmark, result, or report language is published.
5. Route any future Hugging Face-facing card through the release discipline in `hf-card-templates`.

## Public Proof Links

| Repo | Role |
|---|---|
| [franzabner-proof-stack](https://github.com/Franzabner/franzabner-proof-stack) | Public proof routing and status discipline |
| [energy-per-intelligence](https://github.com/Franzabner/energy-per-intelligence) | EPI metric framing and research surface |
| [epi-bench](https://github.com/Franzabner/epi-bench) | EPI tooling scaffold; no validated benchmark claim here |
| [epi-meter](https://github.com/Franzabner/epi-meter) | Public hardware measurement scaffold; no released measurement claim here |
| [hf-card-templates](https://github.com/Franzabner/hf-card-templates) | Hugging Face release-readiness templates and boundary gates |

## What Is Public Here

- Paper scaffold for an attention-head intervention research direction.
- Public-safe research questions and status language.
- Skeleton code and analysis placeholders.
- Boundary notes for future measurement, report, or card publication.

## What Is Not Claimed

This repository does not claim:

- a released attention-head surgery method;
- a validated benchmark;
- evaluated results;
- model weights;
- a dataset;
- a Hugging Face model, dataset, or Space;
- a deployment;
- client or customer use;
- revenue outcomes;
- production readiness;
- a private corpus, training corpus, endpoint, private harness, or company-private infrastructure.

## Human Review Gates

Human review is required before:

- publishing measured energy or accuracy results;
- publishing benchmark outputs;
- publishing raw traces or datasets;
- publishing model artifacts or weights;
- linking to any external Hugging Face artifact;
- changing license posture;
- claiming release, deployment, client usage, or validated method status.

## Boundary

Public examples must be synthetic, scaffolded, or explicitly approved. Private corpora, private model weights, private endpoints, private agent harnesses, private training workflows, private infrastructure, and sealed implementation details stay out of this repository.

## Closing

This repo keeps the question public and the claim boundary strict: explore the method, publish no result before evidence and review.
