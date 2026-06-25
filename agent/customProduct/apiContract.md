# Custom Product API Contract

This document defines the request and response contract for the Custom Product extraction pipeline.

---

## Endpoint

- **Method**: `POST`
- **URL**: `/company/custom-product`
- **Content-Type**: `application/json`
- **Processing**: synchronous (returns structured product JSON)

---

## Request

Exactly **one** source must be provided.

### Website source

```json
{
  "companyId": "clx...",
  "companyDomain": "https://www.example.com/product-page",
  "session_id": "custom-product-session"
}
```

### Image source

```json
{
  "companyId": "clx...",
  "imageBase64": "<base64-encoded bytes>",
  "imageMimeType": "image/png",
  "session_id": "custom-product-session"
}
```

### PDF source

```json
{
  "companyId": "clx...",
  "pdfBase64": "<base64-encoded bytes>",
  "session_id": "custom-product-session"
}
```

### Validation rules

1. `companyId` is required
2. Provide exactly one of: `companyDomain`, `imageBase64`, `pdfBase64`
3. `companyDomain` must start with `https://` (Tavily Extract requirement)
4. `imageMimeType` is used when `imageBase64` is provided (defaults to `image/png`)

---

## Response (200)

```json
{
  "customProduct": {
    "companyId": "clx...",
    "name": "Product Name",
    "description": "Full description...",
    "category": "SaaS",
    "productType": "SERVICE",
    "status": "DRAFT",
    "tagline": "Short tagline",
    "keyBenefits": ["Benefit 1", "Benefit 2"],
    "targetAudience": "SMB marketing teams",
    "keywords": ["keyword1", "keyword2"],
    "toneNotes": "Professional, approachable",
    "mediaUrls": [],
    "faqs": [{"question": "...", "answer": "..."}],
    "certifications": "ISO 27001"
  },
  "extraction": {
    "sourceType": "website",
    "rawContentLength": 8420,
    "tavilyScrapeData": "...(only present for website source)"
  }
}
```

---

## Error responses

| Status | Condition |
|--------|-----------|
| 400 | No source / multiple sources provided |
| 400 | `companyDomain` missing `https://` prefix |
| 400 | Extraction failed (Tavily empty, invalid base64, unreadable PDF) |
| 500 | LLM structuring failure after retries |

Error body shape:

```json
{
  "detail": "Error message"
}
```

---

## Environment variables

- `OPENAI_API_KEY` (required)
- `TAVILY_API_KEY` (required for website source)

---

## Downstream persistence

This service does **not** write to the database. The calling app maps `response.customProduct` to `Prisma CustomProduct.create()`.
