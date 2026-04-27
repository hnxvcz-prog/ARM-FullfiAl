import streamlit as st
import json
import pandas as pd
from src.graph import app_graph
from dotenv import load_dotenv
from fpdf import FPDF
import io
import base64
import os

def get_base64_image(image_path):
    if not os.path.exists(image_path):
        return ""
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()

def icon_html(icon_name, width=28):
    b64 = get_base64_image(f"icons/{icon_name}")
    if b64:
        return f'<img src="data:image/png;base64,{b64}" width="{width}" style="vertical-align: middle; margin-right: 8px; margin-bottom: 4px;">'
    return ""

load_dotenv()

st.set_page_config(page_title="法人金融 ARM 智能文件助手", layout="wide")

st.markdown(f"# {icon_html('home.png', 40)}法人金融 ARM 智能文件查詢平台", unsafe_allow_html=True)

# --- Sidebar ---
st.sidebar.markdown(f"## {icon_html('settings.png', 28)}案件設定", unsafe_allow_html=True)

with open("company_master.json", "r", encoding="utf-8") as f:
    companies = json.load(f)

company_options = {c["company_name"]: c["company_id"] for c in companies}
selected_company_name = st.sidebar.selectbox("請選擇客戶公司", options=list(company_options.keys()))
selected_company_id = company_options[selected_company_name]

st.sidebar.divider()
task_mode = st.sidebar.radio("任務模式", options=["ARM 問答助手", "表單預填助手"])

# Ensure state resets if company or mode changes
if "current_company" not in st.session_state or st.session_state.current_company != selected_company_id:
    st.session_state.current_company = selected_company_id
    if "prefill_result" in st.session_state:
        del st.session_state["prefill_result"]
    if "review_status" in st.session_state:
        del st.session_state["review_status"]

# --- Main Logic ---
if task_mode == "ARM 問答助手":
    st.markdown(f"## {icon_html('user.png', 32)}ARM 問答助手", unsafe_allow_html=True)
    query = st.text_input("請輸入您的問題 (例如：最新董事名單為何？)", placeholder="輸入問題...")
    
    if st.button("開始查詢"):
        if not query:
            st.warning("🔴 請先輸入問題")
        else:
            with st.spinner("系統檢索中..."):
                initial_state = {
                    "company_id": selected_company_id,
                    "task_type": "qa",
                    "query": query,
                    "errors": [],
                    "retrieved_docs": [],
                    "selected_evidence": [],
                    "citations": []
                }
                result = app_graph.invoke(initial_state)
                
                if result.get("errors"):
                    st.error(f"🔴 發生錯誤: {result['errors']}")
                else:
                    st.markdown(f"### {icon_html('check.png', 24)}系統回覆", unsafe_allow_html=True)
                    st.write(result["answer"])
                    
                    st.divider()
                    st.markdown("#### 📄 引用來源與文件片段")
                    for cite in result["citations"]:
                        with st.expander(f"來源：{cite['document_type']} (版本: {cite['version_date']})"):
                            st.write(cite["snippet"])

else:
    st.markdown(f"## {icon_html('menu-burger.png', 32)}申請書預填助手", unsafe_allow_html=True)
    st.info(f"當前案件：{selected_company_name} ({selected_company_id})")
    
    if st.button("開始自動預填"):
        with st.spinner("系統檢索與欄位抽取中..."):
            initial_state = {
                "company_id": selected_company_id,
                "task_type": "form_prefill",
                "errors": [],
                "retrieved_docs": [],
                "selected_evidence": [],
                "extracted_fields": [],
                "human_review_list": []
            }
            result = app_graph.invoke(initial_state)
            
            if result.get("errors"):
                st.error(f"發生錯誤: {result['errors']}")
            else:
                st.session_state.prefill_result = result
                # Initialize review status
                review_status = {}
                for item in result["human_review_list"]:
                    review_status[item['field_id']] = False
                st.session_state.review_status = review_status
                st.success("🔹 表單預填完成！請檢視下方結果。")

    if "prefill_result" in st.session_state:
        result = st.session_state.prefill_result
        
        # Show results table
        df = pd.DataFrame(result["extracted_fields"])
        st.markdown(f"### {icon_html('search.png', 24)}預填結果總覽", unsafe_allow_html=True)
        st.table(df[["field_id", "value", "confidence", "status", "error_msg"]])
        
        # Human Review Section
        review_items = result["human_review_list"]
        all_reviewed = True
        
        if review_items:
            st.divider()
            st.markdown(f"### {icon_html('user.png', 24)}人工覆核清單", unsafe_allow_html=True)
            
            cols = st.columns(2)
            for idx, item in enumerate(review_items):
                field_id = item['field_id']
                is_reviewed = st.session_state.review_status.get(field_id, False)
                
                with cols[idx % 2]:
                    if not is_reviewed:
                        all_reviewed = False
                        with st.container(border=True):
                            st.warning(f"**需覆核欄位：{item['label']} ({field_id})**")
                            for r in item["reasons"]:
                                st.markdown(f"- {r}")
                            
                            # Find current value from extracted fields
                            current_val = next((f["value"] for f in result["extracted_fields"] if f["field_id"] == field_id), item['value'])
                            
                            new_val = st.text_input("確認或修改數值", value=current_val, key=f"input_{field_id}")
                            
                            if st.button("確認並覆核", key=f"btn_{field_id}"):
                                # Update the extracted field value
                                for f in result["extracted_fields"]:
                                    if f["field_id"] == field_id:
                                        f["value"] = new_val
                                        f["status"] = "manually_verified"
                                        f["error_msg"] = None
                                        break
                                # Mark as reviewed
                                st.session_state.review_status[field_id] = True
                                st.rerun()
                    else:
                        current_val = next((f["value"] for f in result["extracted_fields"] if f["field_id"] == field_id), item['value'])
                        st.success(f"🔹 **{item['label']}** 已完成覆核。最終數值：**{current_val}**")
        else:
            st.success("🔹 所有欄位均符合自動化門檻，無須人工覆核。")
            all_reviewed = True

        # Export PDF if all reviewed
        if all_reviewed:
            st.divider()
            st.subheader("📄 匯出文件")
            st.success("🔹 所有項目已覆核完畢，可匯出最終申請書。")
            
            def create_pdf():
                pdf = FPDF()
                pdf.add_page()
                try:
                    # Windows default Chinese font
                    pdf.add_font("msjh", "", "C:\\Windows\\Fonts\\msjh.ttc")
                    pdf.set_font("msjh", size=16)
                except:
                    # Fallback if font fails
                    pass
                
                pdf.cell(200, 10, txt=f"法人開戶申請書 - {selected_company_name}", ln=1, align='C')
                pdf.ln(10)
                
                try:
                    pdf.set_font("msjh", size=12)
                except:
                    pass
                
                for f in result["extracted_fields"]:
                    label = f.get('field_id', '')
                    val = f.get('value', '')
                    pdf.cell(200, 10, txt=f"{label}: {val}", ln=1, align='L')
                    
                pdf_output = io.BytesIO()
                pdf.output(pdf_output)
                return pdf_output.getvalue()

            pdf_bytes = create_pdf()
            st.download_button(
                label="📥 匯出申請書 PDF",
                data=pdf_bytes,
                file_name=f"{selected_company_id}_application_form.pdf",
                mime="application/pdf"
            )

st.sidebar.divider()
st.sidebar.caption("Powered by LangGraph & Gemini")
