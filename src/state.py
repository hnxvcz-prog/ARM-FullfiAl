from typing import List, Dict, Any, TypedDict, Optional
from langchain_core.documents import Document

class GraphState(TypedDict):
    """Represents the state of our LangGraph workflow."""
    # Input
    company_id: str
    task_type: str  # "qa" or "form_prefill"
    query: Optional[str]
    
    # Context / Processed Data
    company_profile: Optional[Dict[str, Any]]
    form_template: Optional[Dict[str, Any]]
    
    # Retrieval
    retrieved_docs: List[Document]
    selected_evidence: List[Document]
    
    # Output - QA
    answer: Optional[str]
    citations: List[Dict[str, Any]]
    
    # Output - Pre-fill
    extracted_fields: List[Dict[str, Any]]
    human_review_list: List[Dict[str, Any]]
    prefill_output: Optional[Dict[str, Any]]
    
    # Control
    errors: List[str]
