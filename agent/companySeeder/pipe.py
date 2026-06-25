import logging

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from agent.companySeeder.functions import (
    CompanySeedState,
    tavily_website_scraper,
    fetch_company_research_raw,
    sanitise_company_research_data,
    fetch_company_research_from_scrape,
    structure_company_profile,
)

logger = logging.getLogger("company_seeder_pipeline")


def sanitiser_router(state: CompanySeedState) -> str:
    """Route to scrape-grounded research when sanitiser detects a conflict."""
    if state.get("research_data_consistent") is False:
        logger.info("[SANITISER_ROUTER] Conflict detected -> fetch_company_research_from_scrape")
        return "fetch_company_research_from_scrape"
    logger.info("[SANITISER_ROUTER] Data consistent -> structure_company_profile")
    return "structure_company_profile"


# ──────────────────────────────────────────────────────────────
# Build Graph
#
#  [1a] tavily_website_scraper     (parallel; skipped when not https://)
#  [1b] fetch_company_research_raw (parallel; unchanged)
#           ↓
#  [2] sanitise_company_research_data
#       ├─ consistent   → structure_company_profile
#       └─ conflict     → fetch_company_research_from_scrape → structure_company_profile
#           ↓
#  [3] structure_company_profile
#           ↓
#         END
# ──────────────────────────────────────────────────────────────

memory = MemorySaver()
workflow = StateGraph(CompanySeedState)

workflow.add_node("tavily_website_scraper", tavily_website_scraper)
workflow.add_node("fetch_company_research_raw", fetch_company_research_raw)
workflow.add_node("sanitise_company_research_data", sanitise_company_research_data)
workflow.add_node("fetch_company_research_from_scrape", fetch_company_research_from_scrape)
workflow.add_node("structure_company_profile", structure_company_profile)

workflow.add_edge(START, "tavily_website_scraper")
workflow.add_edge(START, "fetch_company_research_raw")
workflow.add_edge("tavily_website_scraper", "sanitise_company_research_data")
workflow.add_edge("fetch_company_research_raw", "sanitise_company_research_data")

workflow.add_conditional_edges(
    "sanitise_company_research_data",
    sanitiser_router,
    {
        "fetch_company_research_from_scrape": "fetch_company_research_from_scrape",
        "structure_company_profile": "structure_company_profile",
    },
)
workflow.add_edge("fetch_company_research_from_scrape", "structure_company_profile")
workflow.add_edge("structure_company_profile", END)

company_seeder_app = workflow.compile(checkpointer=memory)


# --- Example input (POST /company/seed) ---
# {
#   "website_url": "https://acme.com",
#   "linkedin_url": "https://www.linkedin.com/company/acme",
#   "session_id": "company-seeder-session"
# }
#
# Graph invoke state (internal):
# {
#   "website_url": "https://acme.com",
#   "linkedin_url": "https://www.linkedin.com/company/acme",
#   "timestamp_iso": null,
#   "tavily_scrape_data": null,
#   "company_research_raw": "",
#   "research_data_consistent": null,
#   "company": {},
#   "brandEntity": {},
#   "offerings": [],
#   "branding": null
# }
#
# --- Example output (HTTP response) ---
# {
#   "company": {
#     "id": "acme_company",
#     "name": "Acme Inc",
#     "slug": "acme-inc",
#     "description": "B2B SaaS for operations teams.",
#     "logoUrl": "https://acme.com/logo.png",
#     "website": "https://acme.com",
#     "email": "hello@acme.com",
#     "createdAt": "2026-03-05T00:00:00.000Z",
#     "updatedAt": "2026-03-05T00:00:00.000Z"
#   },
#   "brandEntity": {
#     "id": "acme-inc_brand_entity",
#     "companyId": "acme_company",
#     "canonicalName": "Acme Inc",
#     "aliases": ["Acme"],
#     "entityType": "Organization",
#     "oneLiner": "Operations software for growing teams.",
#     "about": "Acme builds workflow automation for mid-market companies.",
#     "industry": "Software",
#     "category": "B2B SaaS",
#     "headquartersCity": "San Francisco",
#     "headquartersCountry": "USA",
#     "foundedYear": 2018,
#     "employeeRange": "51-200",
#     "businessModel": "B2B",
#     "topics": ["workflow automation", "operations"],
#     "keywords": ["saas", "automation"],
#     "targetAudiences": ["operations managers"],
#     "authorityScore": null,
#     "citationCount": 0,
#     "lastCrawledAt": null,
#     "completenessScore": 0,
#     "lastEnrichedAt": null,
#     "enrichmentSource": "website + linkedin",
#     "createdAt": "2026-03-05T00:00:00.000Z",
#     "updatedAt": "2026-03-05T00:00:00.000Z"
#   },
#   "offerings": [
#     {
#       "id": "acme-inc_offering_1",
#       "entityId": "acme-inc_brand_entity",
#       "name": "Acme Platform",
#       "slug": "acme-platform",
#       "description": "Core workflow automation product.",
#       "offeringType": "PRODUCT",
#       "url": "https://acme.com/platform",
#       "keywords": ["automation"],
#       "useCases": ["process automation"],
#       "targetAudiences": ["operations teams"],
#       "differentiators": ["no-code setup"],
#       "competitors": ["CompetitorX"],
#       "isPrimary": true,
#       "isActive": true,
#       "createdAt": "2026-03-05T00:00:00.000Z",
#       "updatedAt": "2026-03-05T00:00:00.000Z"
#     }
#   ],
#   "branding": null
# }
