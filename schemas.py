from typing import List, TypedDict, Optional
from pydantic import BaseModel, Field

class ActionItem(BaseModel):
    task: str = Field(description="The actionable task")
    owner: Optional[str] = Field(description="Person or team responsible", default="unassigned")
    dependency: Optional[str] = Field(
        description="What must happen before this task",
        default=None
    )
    deadline: Optional[str] = Field(
        description="Deadline for the task",
        default=None
    )
class ActionList(BaseModel):
    items: List[ActionItem] = Field(description="List of action items found in the document")

class RiskItem(BaseModel):
    risk: str = Field(description="The risk or open issue")
    impact: str = Field(description="Potential impact of the risk")

class RiskList(BaseModel):
    items: List[RiskItem] = Field(description="List of risks found in the document")

class AnalysisState(TypedDict):
    document_text: str
    summary: str
    action_items: List[ActionItem]
    risks: List[RiskItem]