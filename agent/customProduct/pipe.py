import logging

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from agent.customProduct.functions import (
    CustomProductState,
    build_response,
    extract_from_image,
    extract_from_pdf,
    structure_custom_product,
    tavily_website_scraper,
)

logger = logging.getLogger("custom_product_pipeline")


def source_router(state: CustomProductState) -> str:
    """Route to the appropriate extraction node based on source_type."""
    source_type = (state.get("source_type") or "").lower()
    if source_type == "website":
        return "tavily_website_scraper"
    if source_type == "image":
        return "extract_from_image"
    if source_type == "pdf":
        return "extract_from_pdf"
    logger.error("[SOURCE_ROUTER] Unknown source_type=%s", source_type)
    return "tavily_website_scraper"


# ──────────────────────────────────────────────────────────────
# Build Graph
#
#  [1] route_source (conditional)
#       ├─ website → tavily_website_scraper
#       ├─ image   → extract_from_image
#       └─ pdf     → extract_from_pdf
#           ↓
#  [2] structure_custom_product
#           ↓
#  [3] build_response
#           ↓
#         END
# ──────────────────────────────────────────────────────────────

memory = MemorySaver()
workflow = StateGraph(CustomProductState)

workflow.add_node("tavily_website_scraper", tavily_website_scraper)
workflow.add_node("extract_from_image", extract_from_image)
workflow.add_node("extract_from_pdf", extract_from_pdf)
workflow.add_node("structure_custom_product", structure_custom_product)
workflow.add_node("build_response", build_response)

workflow.set_conditional_entry_point(
    source_router,
    {
        "tavily_website_scraper": "tavily_website_scraper",
        "extract_from_image": "extract_from_image",
        "extract_from_pdf": "extract_from_pdf",
    },
)

workflow.add_edge("tavily_website_scraper", "structure_custom_product")
workflow.add_edge("extract_from_image", "structure_custom_product")
workflow.add_edge("extract_from_pdf", "structure_custom_product")
workflow.add_edge("structure_custom_product", "build_response")
workflow.add_edge("build_response", END)

custom_product_app = workflow.compile(checkpointer=memory)
