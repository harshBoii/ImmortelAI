from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class EntityInput(BaseModel):
    name: str
    oneLiner: Optional[str] = None
    website: Optional[str] = None
    offerings: List[Any] = Field(default_factory=list)
    products: List[Any] = Field(default_factory=list)
    differentiators: List[Any] = Field(default_factory=list)
    competitors: List[Any] = Field(default_factory=list)


class CommunicationDnaInput(BaseModel):
    tone: Optional[str] = None
    voice: Optional[str] = None
    brandPersonality: Optional[str] = None
    emotionalIntensity: Optional[str] = None
    headlineStyle: Optional[str] = None
    ctaStyle: Optional[str] = None
    urgencyLevel: Optional[str] = None
    socialProofUsage: Optional[str] = None
    primaryMessagingTheme: Optional[str] = None
    secondaryMessagingTheme: Optional[str] = None
    avoidedMessagingTheme: Optional[str] = None
    readingLevel: Optional[str] = None
    avgSentenceLength: Optional[int] = None
    paragraphDensity: Optional[str] = None
    activeVoicePercentage: Optional[int] = None
    positioningStatement: Optional[str] = None
    valuePropositionStyle: Optional[str] = None
    differentiationStrategy: Optional[str] = None
    introPattern: Optional[str] = None
    storytellingPattern: Optional[str] = None
    conclusionPattern: Optional[str] = None


class AudienceDnaInput(BaseModel):
    primaryPersona: Optional[str] = None
    secondaryPersona: Optional[str] = None
    industryFocus: Optional[str] = None
    technicalLevel: Optional[str] = None
    domainKnowledgeLevel: Optional[str] = None
    audiencePainPoints: List[str] = Field(default_factory=list)
    audienceMotivations: List[str] = Field(default_factory=list)
    audienceObjections: List[str] = Field(default_factory=list)


class ComplianceDnaInput(BaseModel):
    bannedAbsoluteClaims: List[str] = Field(default_factory=list)
    bannedComparativeClaims: List[str] = Field(default_factory=list)
    allowedClaims: List[str] = Field(default_factory=list)
    bannedWords: List[str] = Field(default_factory=list)
    allowedWords: List[str] = Field(default_factory=list)
    fearBasedMarketingAllowed: bool = False
    sensationalLanguageAllowed: bool = False
    politicalContentAllowed: bool = False
    religiousContentAllowed: bool = False
    controversialTopicsAllowed: bool = False
    sourceFileUrl: Optional[str] = None
    sourceFileName: Optional[str] = None


class AeoRequest(BaseModel):
    entity: EntityInput
    intelligence: Dict[str, Any]
    query: str

    topic: Optional[str] = None
    topic_pages: List[str] = Field(default_factory=list)
    topic_page_names: List[str]

    page_type: str = "COMPARISON"
    content_type: str = "BLOG"
    locale: str = "en"
    base_url: str = "https://example.com/aeo"
    same_as_links: List[str] = Field(default_factory=list)
    cluster_id: Optional[str] = None
    published_at: Optional[str] = None
    existing_slugs: List[str] = Field(default_factory=list)
    session_id: str = "api-session"

    communicationDna: Optional[CommunicationDnaInput] = None
    audienceDna: Optional[AudienceDnaInput] = None
    complianceDna: Optional[ComplianceDnaInput] = None


class CompanySeedRequest(BaseModel):
    website_url: str
    linkedin_url: Optional[str] = None
    session_id: str = "company-seeder-session"


class RadarCompanyInput(BaseModel):
    name: str
    website: Optional[str] = None
    linkedin: Optional[str] = None
    about: Optional[str] = None


class RadarOfferingInput(BaseModel):
    product: str
    productType: Optional[str] = None
    url: Optional[str] = None
    differentiators: List[str] = Field(default_factory=list)
    useCases: List[str] = Field(default_factory=list)
    targetAudiences: List[str] = Field(default_factory=list)
    competitorGroups: List[str] = Field(default_factory=list)


class RadarBrandEntityInput(BaseModel):
    category: Optional[str] = None
    topics: List[str] = Field(default_factory=list)
    keywords: List[str] = Field(default_factory=list)
    product: Optional[str] = None
    productType: Optional[str] = None
    url: Optional[str] = None
    differentiators: List[str] = Field(default_factory=list)
    useCases: List[str] = Field(default_factory=list)
    targetAudiences: List[str] = Field(default_factory=list)
    competitorGroups: List[str] = Field(default_factory=list)
    offerings: List[RadarOfferingInput] = Field(default_factory=list)


class CompanyRadarRequest(BaseModel):
    company: RadarCompanyInput
    brandEntity: RadarBrandEntityInput
    llmTopics: List[str] = Field(default_factory=list)
    competitors: List[str] = Field(default_factory=list)
    models: List[str] = Field(default_factory=list)
    session_id: str = "company-radar-session"
    webhookUrl: Optional[str] = None


class MetaAsset(BaseModel):
    id: str
    asset_type: str  # VIDEO|IMAGE
    title: str
    filename: str
    intelligence_status: Optional[str] = None  # READY|PROCESSING|FAILED|null


class MetaAssetIntelligence(BaseModel):
    id: Optional[str] = None
    asset_id: str
    company_id: str
    processed_at: Optional[datetime] = None
    language: Optional[str] = None
    content_type: Optional[str] = None
    duration_seconds: Optional[int] = 0
    theme: Optional[str] = None
    sentiment: Optional[str] = None
    intensity_score: Optional[float] = 0
    spiritual_elements: bool = False
    title_primary: Optional[str] = None
    short_summary: Optional[str] = None
    long_description: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    tone: List[str] = Field(default_factory=list)
    topics: List[str] = Field(default_factory=list)
    target_audience: List[str] = Field(default_factory=list)
    best_platforms: List[str] = Field(default_factory=list)
    visual_context: List[str] = Field(default_factory=list)
    video_genres: List[str] = Field(default_factory=list)
    title_variants: Dict[str, Any] = Field(default_factory=dict)
    chapters: List[Any] = Field(default_factory=list)
    shorts_hooks: List[Any] = Field(default_factory=list)
    clipfox_insights: List[Any] = Field(default_factory=list)
    model_version: Optional[str] = None
    confidence: Optional[float] = 0


class MetaMedia(BaseModel):
    id: str


class MetaAdMetricsLatest(BaseModel):
    recorded_at: Optional[datetime] = None
    date_preset: Optional[str] = None
    impressions: int = 0
    clicks: int = 0
    ctr: float = 0
    spend: float = 0
    cpc: Optional[float] = None
    roas: Optional[float] = None


class WinningFormulaItem(BaseModel):
    asset: MetaAsset
    asset_intelligence: Optional[MetaAssetIntelligence] = None
    meta_media: MetaMedia
    meta_ad_metrics_latest: MetaAdMetricsLatest


class WinningFormulaRequest(BaseModel):
    company_id: str
    meta_integration_id: str
    generated_at: datetime
    items: List[WinningFormulaItem]
    webhook_url: Optional[str] = None


class WinningFormulaJobAck(BaseModel):
    ok: bool
    job_id: str
    company_id: str
    meta_integration_id: str
    generated_at: datetime
    input_summary: Dict[str, Any]


class StandOutProductInput(BaseModel):
    name: str
    shortDescription: str


class CompanyBountyRequest(BaseModel):
    company: RadarCompanyInput
    brandEntity: RadarBrandEntityInput
    competitors: List[str] = Field(default_factory=list)
    models: List[str] = Field(default_factory=list)
    standOutProducts: List[StandOutProductInput] = Field(default_factory=list)
    session_id: str = "company-bounty-session"


class CustomProductRequest(BaseModel):
    companyId: str
    companyDomain: Optional[str] = None
    imageBase64: Optional[str] = None
    imageMimeType: Optional[str] = "image/png"
    pdfBase64: Optional[str] = None
    session_id: str = "custom-product-session"
