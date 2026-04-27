from langgraph.graph import StateGraph, END
from src.state import GraphState
from src.nodes import (
    intent_router,
    load_company_profile,
    retrieve_documents,
    evidence_selector,
    answer_generator,
    load_form_template,
    field_extractor,
    rule_validator,
    confidence_scorer,
    human_review_gate,
    generate_prefill_output
)

def create_graph():
    workflow = StateGraph(GraphState)

    # Add Nodes
    workflow.add_node("intent_router", intent_router)
    workflow.add_node("load_company_profile", load_company_profile)
    workflow.add_node("retrieve_documents", retrieve_documents)
    workflow.add_node("evidence_selector", evidence_selector)
    workflow.add_node("answer_generator", answer_generator)
    workflow.add_node("load_form_template", load_form_template)
    workflow.add_node("field_extractor", field_extractor)
    workflow.add_node("rule_validator", rule_validator)
    workflow.add_node("confidence_scorer", confidence_scorer)
    workflow.add_node("human_review_gate", human_review_gate)
    workflow.add_node("generate_prefill_output", generate_prefill_output)

    # Build Edges
    workflow.set_entry_point("intent_router")
    
    # Conditional edge from router
    workflow.add_conditional_edges(
        "intent_router",
        lambda x: x["task_type"],
        {
            "qa": "load_company_profile",
            "form_prefill": "load_company_profile"
        }
    )
    
    workflow.add_edge("load_company_profile", "retrieve_documents")
    workflow.add_edge("retrieve_documents", "evidence_selector")
    
    # Conditional edge from evidence selector
    workflow.add_conditional_edges(
        "evidence_selector",
        lambda x: x["task_type"],
        {
            "qa": "answer_generator",
            "form_prefill": "load_form_template"
        }
    )
    
    # QA Path
    workflow.add_edge("answer_generator", END)
    
    # Form Pre-fill Path
    workflow.add_edge("load_form_template", "field_extractor")
    workflow.add_edge("field_extractor", "rule_validator")
    workflow.add_edge("rule_validator", "confidence_scorer")
    workflow.add_edge("confidence_scorer", "human_review_gate")
    workflow.add_edge("human_review_gate", "generate_prefill_output")
    workflow.add_edge("generate_prefill_output", END)

    return workflow.compile()

app_graph = create_graph()
