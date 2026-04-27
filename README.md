# ARM LangGraph MVP Mock Dataset

用途：用於建立 LangGraph MVP，測試法人金融 ARM 文件查詢與表單預填流程。

## 檔案說明
- `company_master.json/csv`：5 家模擬法人客戶主檔。
- `document_master.json/csv`：模擬文件 metadata，可作為檢索過濾條件。
- `source_documents/`：每家公司 3-4 份文字版來源文件，可直接切 chunk 建向量庫。
- `form_template.json`：法人開戶申請書欄位 schema、來源優先順序、信心分數門檻。
- `expected_prefill_results.json`：每家公司預期結果，用於單元測試與人工驗證。
- `法人開戶申請書_MVP_空白模板.docx`：給使用者看的申請表空白版。

## 建議測試任務
1. C001：文件完整，應多數欄位可自動預填。
2. C002：缺 UBO 聲明書，應列入缺件與人工覆核。
3. C003：UBO 聲明與股東名冊持股比例不一致，應偵測衝突。
4. C004：授權書過期，應進入人工覆核。
5. C005：掃描品質差，應降低信心分數並要求覆核。
