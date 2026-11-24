"""Engine service: the only code in Immortel that calls answer-engine APIs.

Modules:
  config    – engines.yaml loading, key availability, cost calculation
  adapters  – one adapter per engine, returning a common answer shape
  textutil  – URL normalisation, personal-data redaction, small text helpers
  analysis  – brand / competitor mentions, citation normalisation, claims
  guard     – topic guard + moderation for visitor follow-ups
  chat_intel – per-turn signals, summaries, digests, brand-layer answers
  crawler   – AI-crawler readability audit
  sources   – source classification and presence checks
  routes    – FastAPI router exposing all of the above
"""
