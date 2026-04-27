import json
from typing import Dict, Any, List
from src.state import GraphState
from src.database import VectorDBManager
from src.llm import get_llm
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser
from datetime import datetime

# Initialize VectorDB
db_manager = VectorDBManager()

def intent_router(state: GraphState) -> Dict[str, Any]:
    """Determine if the task is QA or Form Pre-fill."""
    # In a real scenario, this could be an LLM call. 
    # For now, we trust the input task_type.
    return {"task_type": state["task_type"]}

def load_company_profile(state: GraphState) -> Dict[str, Any]:
    """Load company master data."""
    company_id = state["company_id"]
    with open("company_master.json", "r", encoding="utf-8") as f:
        companies = json.load(f)
    
    profile = next((c for c in companies if c["company_id"] == company_id), None)
    if not profile:
        return {"errors": [f"Company {company_id} not found."]}
    
    return {"company_profile": profile}

def retrieve_documents(state: GraphState) -> Dict[str, Any]:
    """Search for relevant document chunks in ChromaDB."""
    company_id = state["company_id"]
    query = state.get("query") or "公司基本資料與受益人授權資訊"
    
    # Increase k for pre-fill to get more context
    k = 10 if state["task_type"] == "form_prefill" else 5
    docs = db_manager.query(company_id=company_id, query_text=query, k=k)
    
    return {"retrieved_docs": docs}

def evidence_selector(state: GraphState) -> Dict[str, Any]:
    """Filter to keep only the latest versions and relevant evidence."""
    docs = state["retrieved_docs"]
    # Group by document_type and pick latest version_date if is_latest is not sufficient
    # For this MVP, we mainly ensure company_id matches (already filtered in query)
    # and we might prioritize documents marked as is_latest.
    
    selected = [d for d in docs if d.metadata.get("is_latest")]
    if not selected:
        selected = docs # Fallback to all retrieved if none marked latest
        
    return {"selected_evidence": selected}

def answer_generator(state: GraphState) -> Dict[str, Any]:
    """Generate answer for QA task with citations."""
    llm = get_llm()
    query = state["query"]
    evidence = state["selected_evidence"]
    
    context = "\n\n".join([
        f"文件: {d.metadata['document_type']} (日期: {d.metadata['version_date']})\n內容: {d.page_content}"
        for d in evidence
    ])
    
    prompt = f"""你是一位專業的銀行 ARM 助手。請根據以下參考文件回答使用者的問題。
回答時請務必：
1. 引用來源文件名稱與日期。
2. 若資訊不足，請明確告知。
3. 使用繁體中文。

參考文件：
{context}

使用者問題：{query}
"""
    
    response = llm.invoke([HumanMessage(content=prompt)])
    
    # Extract citations (simple version)
    citations = []
    for d in evidence:
        citations.append({
            "document_type": d.metadata["document_type"],
            "version_date": d.metadata["version_date"],
            "snippet": d.page_content[:100] + "..."
        })
        
    return {"answer": response.content, "citations": citations}

# --- Form Pre-fill Nodes ---

def load_form_template(state: GraphState) -> Dict[str, Any]:
    """Load the form template schema."""
    with open("form_template.json", "r", encoding="utf-8") as f:
        template = json.load(f)
    return {"form_template": template}

class FieldExtraction(BaseModel):
    field_id: str = Field(description="The unique ID of the field from the template")
    value: str = Field(description="The extracted value for the field")
    source_document: str = Field(description="The name of the source document used")
    reliability_score: int = Field(description="來源可靠度分數 (0~100)：第一優先來源為 100，次要來源為 70 以下。")
    clarity_score: int = Field(description="文字清晰度分數 (0~100)：文字清晰為 100，有模糊備註則 60 以下。")
    consistency_score: int = Field(description="資訊一致性分數 (0~100)：無衝突為 100，有衝突則 40 以下。")
    reasoning: str = Field(description="簡述這三個維度的評分依據，特別是低分原因，方便審查員比對。")

class MultiFieldExtraction(BaseModel):
    extractions: List[FieldExtraction]

def field_extractor(state: GraphState) -> Dict[str, Any]:
    """Extract fields from evidence using LLM."""
    llm = get_llm()
    template = state["form_template"]
    evidence = state["selected_evidence"]
    
    context = "\n\n".join([
        f"文件: {d.metadata['document_type']} (日期: {d.metadata['version_date']})\n內容: {d.page_content}"
        for d in evidence
    ])
    
    parser = PydanticOutputParser(pydantic_object=MultiFieldExtraction)
    
    fields_desc = "\n".join([f"- {f['field_id']}: {f['label']} (優先來源: {', '.join(f['source_priority'])})" for f in template["fields"]])
    
    prompt = f"""你是一位專業的銀行審查資料抽取專家。請根據參考文件，提取法人開戶申請書所需的欄位。

【多維度評分指引】：
請針對每個提取的欄位，分別給予三個維度的分數（0~100）：
1. 來源可靠度 (reliability_score)：若從第一優先文件取得給 95~100 分；若從次要文件推測給 60~80 分；完全找不到給 0 分。
2. 文字清晰度 (clarity_score)：若文件資料清晰無備註給 95~100 分；若文件標示「模糊」或「品質差」請給 30~60 分。
3. 資訊一致性 (consistency_score)：若無任何衝突給 95~100 分；若不同文件針對該欄位有相左資訊（例如持股比例不同）請給 20~40 分。
4. 缺件情況：若找不到任何資訊，value 填 "N/A"，所有分數皆為 0。

待提取欄位（含優先來源清單）：
{fields_desc}

參考文件：
{context}

{parser.get_format_instructions()}
"""
    
    response = llm.invoke([HumanMessage(content=prompt)])
    try:
        parsed_output = parser.parse(response.content)
        return {"extracted_fields": [e.dict() for e in parsed_output.extractions]}
    except Exception as e:
        return {"errors": [f"Extraction failed: {str(e)}"], "extracted_fields": []}

def rule_validator(state: GraphState) -> Dict[str, Any]:
    """Validate extracted values against rules."""
    extractions = state["extracted_fields"]
    template = state["form_template"]
    
    validated_fields = []
    for ext in extractions:
        field_def = next((f for f in template["fields"] if f["field_id"] == ext["field_id"]), None)
        status = "valid"
        error_msg = None
        
        if ext["value"] == "N/A" or not ext["value"]:
            if field_def and field_def.get("required"):
                status = "missing"
                error_msg = "必填欄位缺失"
        
        # Simple Taiwan Tax ID validation (8 digits)
        if field_def and field_def.get("validation") == "taiwan_tax_id_8_digits":
            if ext["value"] != "N/A" and not (ext["value"].isdigit() and len(ext["value"]) == 8):
                status = "invalid"
                error_msg = "統一編號格式錯誤 (需為8位數字)"
                
        # Date expiry check
        if field_def and field_def.get("validation") == "date_not_expired":
             if ext["value"] != "N/A":
                try:
                    # Expecting YYYY-MM-DD or similar
                    target_date = datetime.strptime(ext["value"], "%Y-%m-%d")
                    if target_date < datetime.now():
                        status = "expired"
                        error_msg = "文件已過期"
                except:
                    pass # Skip if date format mismatch for MVP
        
        ext["status"] = status
        ext["error_msg"] = error_msg
        validated_fields.append(ext)
        
    return {"extracted_fields": validated_fields}

def confidence_scorer(state: GraphState) -> Dict[str, Any]:
    """Aggregate confidence from 3 dimensions."""
    extractions = state["extracted_fields"]
    for ext in extractions:
        rel = ext.get("reliability_score", 100)
        cla = ext.get("clarity_score", 100)
        con = ext.get("consistency_score", 100)
        ext["confidence"] = int((rel + cla + con) / 3)
    return {"extracted_fields": extractions}

def human_review_gate(state: GraphState) -> Dict[str, Any]:
    """Determine which fields need human review."""
    extractions = state["extracted_fields"]
    template = state["form_template"]
    review_list = []
    
    for ext in extractions:
        field_def = next((f for f in template["fields"] if f["field_id"] == ext["field_id"]), None)
        needs_review = False
        reasons = []
        
        # Reason 1: Low confidence
        threshold = field_def.get("auto_fill_threshold", 0.9) if field_def else 0.9
        threshold_100 = int(threshold * 100)
        if ext["confidence"] < threshold_100:
            needs_review = True
            llm_reasoning = ext.get("reasoning", "無特別說明")
            reasons.append(f"信心分數 ({ext['confidence']} 分) 低於門檻 ({threshold_100} 分)。AI 說明：{llm_reasoning}")
            
        # Reason 2: Validation status
        if ext["status"] != "valid":
            needs_review = True
            reasons.append(f"驗證狀態異常: {ext['error_msg']}")
            
        # Reason 3: High risk field
        if field_def and field_def.get("high_risk"):
            needs_review = True
            reasons.append("高風險欄位，強制人工覆核")
            
        if needs_review:
            review_list.append({
                "field_id": ext["field_id"],
                "label": field_def["label"] if field_def else ext["field_id"],
                "value": ext["value"],
                "reasons": reasons
            })
            
    return {"human_review_list": review_list}

def generate_prefill_output(state: GraphState) -> Dict[str, Any]:
    """Final summary of pre-fill results."""
    return {"prefill_output": {
        "company_name": state["company_profile"].get("company_name"),
        "total_fields": len(state["extracted_fields"]),
        "review_required": len(state["human_review_list"])
    }}
