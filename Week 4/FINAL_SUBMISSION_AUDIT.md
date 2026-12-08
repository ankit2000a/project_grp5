# CSIT332 Step 4 — Final Submission Quality Assurance Audit

**Official Course Group:** Group 2 *(Repository Identity: Group 5)*  
**Audit Date:** 2026-12-08  
**Step 4 Analysis Commit:** `b7133a6d581c59815a562179c5e58d7439ccf3da`  
**Group 4 Comparison Commit:** `c0216e951432b5e28b216df5ae8dc2bca0672c3e`

---

## PASS / WARNING / FAIL Checklist

| Check | Status | Evidence |
| :--- | :---: | :--- |
| Report numbers match actual output CSVs | **PASS** | Verified against `task1_cv5_cross_dataset_summary.csv`, `task2_planning_calculator.csv`, `task3_ordering_reliability_table.csv`, `task4_headline_verdicts.csv`, `mapping.csv`. |
| Shared context paragraph preserved verbatim | **PASS** | Exact text from `csit332_step4_instructions.docx` included in Section 1 of `FINAL_COMPONENT_C_REPORT.md` and `.pdf`. |
| PDF report is readable and 4–6 pages | **PASS** | `Week 4/FINAL_COMPONENT_C_REPORT.pdf` verified at **5 pages** with embedded high-res plots and numbered footers. |
| Presentation is 8–10 min with all 4 speakers | **PASS** | `Week 4/FINAL_COMPONENT_C_PRESENTATION.pptx` (8 slides) + `Week 4/FINAL_PRESENTATION_SCRIPT.md` (~9 min total: Akshay, Jitendra, Shaun, Krishang). |
| Group 4 comparison accurately represented | **PASS** | `Week 4/GROUP_2_VS_GROUP_4_COMPARISON.md` and `outputs/group_2_vs_group_4_comparison.csv` document identical headline verdicts (60/76 = 78.9%) and tie-handling differences. |
| Automated test suite passes | **PASS** | `Week 4/verify_step4.py` passed **10/10 tests (100%)**. |
| Reproducibility from fresh clone | **PASS** | `Week 4/README.md` + pinned `Week 4/requirements.txt` + relative paths in all scripts. |
| Weeks 1–3 & original Task 1–4 outputs untouched | **PASS** | Zero modifications to `Week 1/`, `Week 2/`, `Week 3/`, or original `Week 4/outputs/*.csv`. |
| Unresolved issues / warnings | **WARNING** | `python-pptx` was installed in the local Miniconda environment for PPTX generation (not required to run `generate_step4_deliverables.py` or `verify_step4.py`). |
| Failures | **FAIL: 0** | None. |
