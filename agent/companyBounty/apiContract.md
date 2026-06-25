# Company Bounty API Contract

This document defines the request and response contract for the Company Bounty pipeline.

The pipeline discovers AEO niche topics for a company, generates search prompts per niche, runs Tavily web search, synthesizes recommendations, parses cited companies, and returns structured analysis with estimated revenue per prompt.

---

## Endpoint

- **Method**: `POST`
- **URL**: `/company/bounty`
- **Content-Type**: `application/json`
- **Processing**: synchronous (returns full result when the pipeline completes)

### Headers

- `Content-Type: application/json`

### Environment variables

- `OPENAI_API_KEY` (required)
- `TAVILY_API_KEY` (required for web search step)

---

## Request body

### Top-level fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `company` | `RadarCompanyInput` | yes | Company identity and URLs |
| `brandEntity` | `RadarBrandEntityInput` | yes | Brand/category context used for niche discovery |
| `competitors` | `string[]` | no | Competitor names (default `[]`) |
| `models` | `string[]` | no | LLM model aliases for downstream steps (default `[]`; Tavily is used when empty) |
| `standOutProducts` | `StandOutProductInput[]` | no | Standout products passed into niche discovery and prompt generation (default `[]`) |
| `session_id` | `string` | no | LangGraph thread id (default `"company-bounty-session"`) |

### `company` (`RadarCompanyInput`)

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `name` | `string` | yes | Company name |
| `website` | `string` | no | Company website URL |
| `linkedin` | `string` | no | LinkedIn company URL |
| `about` | `string` | no | Short company description |

### `brandEntity` (`RadarBrandEntityInput`)

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `category` | `string` | no | Product/service category |
| `topics` | `string[]` | no | Core topics (default `[]`) |
| `keywords` | `string[]` | no | SEO/AEO keywords (default `[]`) |
| `product` | `string` | no | Primary product name |
| `productType` | `string` | no | Product type label |
| `url` | `string` | no | Primary product or brand URL |
| `differentiators` | `string[]` | no | Differentiators (default `[]`) |
| `useCases` | `string[]` | no | Use cases (default `[]`) |
| `targetAudiences` | `string[]` | no | Target audiences (default `[]`) |
| `competitorGroups` | `string[]` | no | Competitor group labels (default `[]`) |
| `offerings` | `RadarOfferingInput[]` | no | Offering list (default `[]`) |

### `brandEntity.offerings[]` (`RadarOfferingInput`)

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `product` | `string` | yes | Offering name |
| `productType` | `string` | no | Offering type |
| `url` | `string` | no | Offering URL |
| `differentiators` | `string[]` | no | Differentiators (default `[]`) |
| `useCases` | `string[]` | no | Use cases (default `[]`) |
| `targetAudiences` | `string[]` | no | Target audiences (default `[]`) |
| `competitorGroups` | `string[]` | no | Competitor groups (default `[]`) |

### `standOutProducts[]` (`StandOutProductInput`)

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `name` | `string` | yes | Product name |
| `shortDescription` | `string` | yes | Short product description |

When provided, standout products are included in the LLM context for `discover_niches` and `generate_niche_prompts`.

---

## Example request

```json
{
  "company": {
    "name": "WATI",
    "website": "https://www.wati.io",
    "linkedin": "https://www.linkedin.com/company/watiglobal/",
    "about": "WhatsApp CRM and automation platform for growing businesses"
  },
  "brandEntity": {
    "category": "WhatsApp CRM",
    "topics": [
      "whatsapp crm",
      "whatsapp automation",
      "customer messaging",
      "chatbot platform"
    ],
    "keywords": [
      "whatsapp business api",
      "whatsapp marketing",
      "whatsapp chatbot"
    ],
    "product": "WATI Platform",
    "productType": "SERVICE",
    "url": "https://www.wati.io",
    "differentiators": ["No-code setup", "WhatsApp-native workflows"],
    "useCases": ["Customer support", "Lead generation"],
    "targetAudiences": ["SMBs", "E-commerce brands"],
    "competitorGroups": ["Messaging platforms"],
    "offerings": [
      {
        "product": "WhatsApp Broadcast",
        "productType": "SERVICE",
        "url": "https://www.wati.io/broadcast",
        "differentiators": ["Audience segmentation"],
        "useCases": ["Promotional campaigns"],
        "targetAudiences": ["Marketing teams"],
        "competitorGroups": []
      }
    ]
  },
  "competitors": ["Twilio", "Respond.io", "Gupshup", "MessageBird"],
  "standOutProducts": [
    {
      "name": "WhatsApp Broadcast",
      "shortDescription": "Bulk WhatsApp messaging with audience segmentation"
    }
  ],
  "models": ["gpt-4o"],
  "session_id": "bounty-test-001"
}
```

---

## Response (200)

Returns `state.result` from the LangGraph pipeline.

### Top-level fields

| Field | Type | Description |
|-------|------|-------------|
| `niches` | `NicheResult[]` | Discovered niches with generated prompts |
| `summary` | `Summary` | Aggregate counts |
| `topic_prompt_analysis` | `TopicPromptAnalysis[]` | Enriched per-topic analysis with links and revenue |
| `raw_responses_with_prompt` | `RawResponse[]` | Raw Tavily/LLM responses keyed by prompt |
| `responses_by_prompt` | `object` | Map of prompt string → model responses |
| `revenue_by_prompt` | `object` | Map of prompt string → revenue estimate |
| `citations` | `Citation[]` | Parsed company rankings per prompt/model |

### `niches[]`

| Field | Type | Description |
|-------|------|-------------|
| `topic` | `string` | Niche topic title |
| `description` | `string` | Why this niche is a high-value AEO opportunity |
| `difficulty` | `"easy" \| "medium" \| "hard"` | Difficulty rating |
| `prompts` | `PromptItem[]` | Generated search prompts for this niche |
| `prompt_count` | `number` | Number of prompts in this niche |

### `niches[].prompts[]` (`PromptItem`)

| Field | Type | Description |
|-------|------|-------------|
| `prompt` | `string` | User-style search query |
| `reason` | `string` | Why this prompt can increase citation probability |
| `use` | `string` | Suggested content/page to target this prompt |

### `summary`

| Field | Type | Description |
|-------|------|-------------|
| `total_niches` | `number` | Total niche topics returned |
| `total_prompts` | `number` | Total prompts across all niches |
| `by_difficulty` | `object` | Counts keyed by `easy`, `medium`, `hard` |

### `topic_prompt_analysis[]`

| Field | Type | Description |
|-------|------|-------------|
| `topic` | `string` | Niche topic title |
| `link` | `string` | Suggested insights page URL |
| `reason` | `string` | Topic rationale |
| `use` | `string` | Suggested content strategy for the topic |
| `prompts` | `AnalyzedPrompt[]` | Enriched prompt objects |

### `topic_prompt_analysis[].prompts[]` (`AnalyzedPrompt`)

| Field | Type | Description |
|-------|------|-------------|
| `prompt` | `string` | Search query text |
| `link` | `string` | Suggested page URL for this prompt |
| `reason` | `string` | Prompt rationale |
| `use` | `string` | Suggested content use |
| `cited_companies_by_model` | `CitedCompaniesByModel[]` | Companies cited per model for this prompt |
| `estimated_revenue` | `EstimatedRevenue` | Revenue estimate for this prompt |

### `cited_companies_by_model[]`

| Field | Type | Description |
|-------|------|-------------|
| `model` | `string` | Model or source name (e.g. `tavily`) |
| `companies` | `CompanyRank[]` | Ranked companies |

### `CompanyRank`

| Field | Type | Description |
|-------|------|-------------|
| `name` | `string` | Company name |
| `product` | `string` | Product name if available |
| `rank` | `number` | Rank position |

### `EstimatedRevenue`

| Field | Type | Description |
|-------|------|-------------|
| `monthlyPromptReach` | `number` | Estimated monthly reach for the prompt |
| `visibilityWeight` | `number` | Visibility weight based on mention rate and rank |
| `ctr` | `number` | Click-through rate assumption |
| `cvr` | `number` | Conversion rate assumption |
| `aov` | `number` | Average order value assumption |
| `estimatedRevenue` | `number` | Estimated monthly revenue |

### `raw_responses_with_prompt[]`

| Field | Type | Description |
|-------|------|-------------|
| `prompt` | `string` | Prompt text |
| `model` | `string` | Model/source used |
| `response` | `string \| object` | Raw response payload |
| `error` | `string \| null` | Error message if the call failed |

### `responses_by_prompt`

Object keyed by prompt string. Each value is an array of:

```json
{
  "model": "tavily",
  "response": {},
  "error": null
}
```

### `revenue_by_prompt`

Object keyed by prompt string. Each value matches `EstimatedRevenue`.

### `citations[]`

| Field | Type | Description |
|-------|------|-------------|
| `prompt` | `string` | Prompt text |
| `model` | `string` | Model/source name |
| `companies` | `CompanyRank[]` | Parsed ranked companies |

---

## Example response

```json
{
  "niches": [
    {
      "topic": "WhatsApp Broadcast for E-commerce Brands",
      "description": "Narrow niche focused on bulk WhatsApp campaigns for online retailers.",
      "difficulty": "medium",
      "prompts": [
        {
          "prompt": "Best WhatsApp broadcast tools for Indian e-commerce brands",
          "reason": "Intent-rich, geography-qualified query likely to cite specialized providers.",
          "use": "Comparison/FAQ page targeting broadcast use cases."
        },
        {
          "prompt": "How can Indian D2C brands use WhatsApp broadcast for festive sales?",
          "reason": "Seasonal, audience-specific query with clear product fit.",
          "use": "Use-case article with implementation steps."
        },
        {
          "prompt": "WhatsApp broadcast vs email marketing for Indian SMBs",
          "reason": "Comparison query surfaces alternatives and positions the product.",
          "use": "Comparison blog with benchmarks and scenarios."
        }
      ],
      "prompt_count": 3
    }
  ],
  "summary": {
    "total_niches": 3,
    "total_prompts": 9,
    "by_difficulty": {
      "easy": 1,
      "medium": 1,
      "hard": 1
    }
  },
  "topic_prompt_analysis": [
    {
      "topic": "WhatsApp Broadcast for E-commerce Brands",
      "link": "https://www.wati.io/insights/whatsapp-broadcast-for-e-commerce-brands",
      "reason": "Narrow niche focused on bulk WhatsApp campaigns for online retailers.",
      "use": "Use this niche topic to create dedicated AEO pages that answer high-intent questions.",
      "prompts": [
        {
          "prompt": "Best WhatsApp broadcast tools for Indian e-commerce brands",
          "link": "https://www.wati.io/insights/best-whatsapp-broadcast-tools-for-indian-e-commerce-brands",
          "reason": "Intent-rich, geography-qualified query likely to cite specialized providers.",
          "use": "Comparison/FAQ page targeting broadcast use cases.",
          "cited_companies_by_model": [
            {
              "model": "tavily",
              "companies": [
                { "name": "WATI", "product": "WhatsApp Broadcast", "rank": 1 },
                { "name": "Respond.io", "product": "", "rank": 2 }
              ]
            }
          ],
          "estimated_revenue": {
            "monthlyPromptReach": 1200,
            "visibilityWeight": 0.72,
            "ctr": 0.12,
            "cvr": 0.03,
            "aov": 50.0,
            "estimatedRevenue": 155.52
          }
        }
      ]
    }
  ],
  "raw_responses_with_prompt": [
    {
      "prompt": "Best WhatsApp broadcast tools for Indian e-commerce brands",
      "model": "tavily",
      "response": {
        "query": "Best WhatsApp broadcast tools for Indian e-commerce brands",
        "results": []
      },
      "error": null
    }
  ],
  "responses_by_prompt": {
    "Best WhatsApp broadcast tools for Indian e-commerce brands": [
      {
        "model": "tavily",
        "response": {
          "query": "Best WhatsApp broadcast tools for Indian e-commerce brands",
          "results": []
        },
        "error": null
      }
    ]
  },
  "revenue_by_prompt": {
    "Best WhatsApp broadcast tools for Indian e-commerce brands": {
      "monthlyPromptReach": 1200,
      "visibilityWeight": 0.72,
      "ctr": 0.12,
      "cvr": 0.03,
      "aov": 50.0,
      "estimatedRevenue": 155.52
    }
  },
  "citations": [
    {
      "prompt": "Best WhatsApp broadcast tools for Indian e-commerce brands",
      "model": "tavily",
      "companies": [
        { "name": "WATI", "product": "WhatsApp Broadcast", "rank": 1 },
        { "name": "Respond.io", "product": "", "rank": 2 }
      ]
    }
  ]
}
```

---

## Error responses

| Status | Condition |
|--------|-----------|
| 422 | Request body fails Pydantic validation |
| 500 | Pipeline failure (missing API keys, LLM/Tavily errors, etc.) |

FastAPI validation error body:

```json
{
  "detail": [
    {
      "loc": ["body", "company", "name"],
      "msg": "Field required",
      "type": "missing"
    }
  ]
}
```

---

## Pipeline overview

```mermaid
flowchart TD
  discover_niches --> generate_niche_prompts
  generate_niche_prompts --> run_web_search
  run_web_search --> run_web_search_synth
  run_web_search_synth --> parse_responses
  parse_responses --> build_response
```

1. **discover_niches** — LLM identifies niche topics (uses `standOutProducts` when provided)
2. **generate_niche_prompts** — LLM generates prompts per niche (uses `standOutProducts` when provided)
3. **run_web_search** — Tavily search per prompt
4. **run_web_search_synth** — LLM synthesizes recommendations from Tavily results
5. **parse_responses** — Extract ranked companies per prompt
6. **build_response** — Assemble final JSON response

---

## Notes

- Default pipeline generates **3 niches** with **3 prompts each** (configurable in `agent/companyBounty/functions.py`).
- `standOutProducts` is optional input only; it is **not** echoed in the response.
- `session_id` is used as the LangGraph `thread_id` for checkpointing.
