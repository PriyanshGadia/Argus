# 📜 SEBI NISM-Series-XV: Research Analyst Certification & Registration Roadmap

This guide outlines the step-by-step procedure for obtaining the **NISM Series XV (Research Analyst) Certification** and filing for **SEBI Research Analyst (RA) Registration** under the *SEBI (Research Analysts) Regulations, 2014* (amended up to 2026).

---

## 🎯 Phase 1: NISM-Series-XV: Research Analyst Certification Examination

### 1. Exam Specifications
- **Exam Name:** NISM-Series-XV: Research Analyst Certification Examination
- **Target Audience:** Individuals seeking registration as SEBI Research Analysts, research associates, and quant model creators publishing investment recommendations or reports.
- **Duration:** 2 Hours (120 minutes)
- **Question Format:** 100 Multiple Choice Questions (1 mark each)
- **Passing Score:** 60% (60 marks out of 100)
- **Negative Marking:** 25% (0.25 marks deducted for each incorrect answer)
- **Validity:** 3 Years from examination pass date
- **Exam Fee:** ₹1,500 + GST (Subject to NISM revisions)

### 2. Registration Steps for NISM Exam
1. Navigate to the official NISM Certification portal: [certifications.nism.ac.in](https://certifications.nism.ac.in)
2. Create an account / Log in with your Permanent Account Number (PAN) and Aadhaar/Govt ID.
3. Select **"Enrolment"** $\to$ **"NISM-Series-XV: Research Analyst Certification Examination"**.
4. Choose Exam Mode:
   - **Test Center Mode:** In-person testing at accredited NISM / NSE / BSE exam centers across major Indian cities (Recommended for network stability).
   - **Remote Proctored Mode:** Online proctored test from home (requires webcam and dual-camera setup).
5. Select preferred date slot (typically available within 7–14 days) and complete fee payment.
6. Download the official NISM Study Material workbook (PDF provided immediately upon enrollment).

### 3. Key Curriculum Focus Areas
- **Macro & Microeconomic Analysis:** Indian financial markets, GDP dynamics, fiscal/monetary policy, inflation, and interest rate transmission.
- **Industry & Sector Analysis:** Porter's Five Forces, life-cycle stages, competitive positioning.
- **Company Analysis (Quantitative & Qualitative):** Financial statement analysis, revenue drivers, operating margins, ROCE, ROE, cash flow conversion, and balance sheet strength.
- **Valuation Multiples & DCF:** P/E, P/B, EV/EBITDA, Dividend Yield, Free Cash Flow to Firm (FCFF), Cost of Capital (WACC).
- **SEBI Regulatory Framework:** SEBI (Research Analysts) Regulations 2014, Code of Conduct, conflict of interest management, insider trading prevention (PIT Regulations), and mandatory report disclaimers.

---

## 🏛️ Phase 2: SEBI Research Analyst (RA) Registration Process

Once the NISM-XV certification is secured, an individual or entity can apply to SEBI for a formal Certificate of Registration as a Research Analyst.

### 1. Eligibility Criteria (Individual Applicant)
- **Educational Qualification:** Professional qualification / Post-graduate degree or diploma in finance, accountancy, business management, commerce, economics, capital markets, or CFA charter.
- **Certification:** Valid NISM Series XV certificate.
- **Net Worth Requirement:**
  - **Individual / Partnership:** Minimum tangible net worth of **₹25 Lakhs** (certified by a Chartered Accountant).
  - **Body Corporate / LLP:** Minimum tangible net worth of **₹50 Lakhs**.
- **Fit and Proper Person:** Criteria as specified in Schedule II of the *SEBI (Intermediaries) Regulations, 2008*.

### 2. Application Submission via SEBI SI Portal
1. Register on the SEBI Intermediary Portal: [siportal.sebi.gov.in](https://siportal.sebi.gov.in)
2. Fill **Form A** under the *SEBI (Research Analysts) Regulations, 2014*.
3. Upload supporting documents:
   - NISM Series XV Pass Certificate.
   - Educational & professional qualification degrees.
   - CA-certified Net Worth Certificate with UDIN.
   - Detailed Business Plan & Operational Infrastructure document (mentioning algorithmic/quantitative models, data sources, and risk management systems).
   - Standard Operating Procedure (SOP) for managing conflicts of interest, personal trading disclosures, and supervisory controls.
   - Standard Research Report Template containing the mandatory statutory disclosure footer.
4. Pay Application Fee: ₹5,000 + GST to SEBI online.
5. Upon SEBI review and clearance, pay Registration Fee (₹10,000 for Individuals / ₹5,00,000 for Corporates) for a 5-year registration term.

---

## 🛡️ Phase 3: Compliance Obligations for Active SEBI RAs

1. **Mandatory Research Report Disclosures:** Every research report / equity note must disclose:
   - Ownership and material conflicts of interest.
   - Financial interest in the subject company (last 12 months).
   - Compensation received from the subject company.
2. **Record Keeping:** Maintain all research notes, data inputs, and model runs for a minimum period of **5 years**.
3. **Mandatory Disclaimer Footer:** Fixed disclaimer serialized on all research deliverables (already built and enforced in Argus Sentinel via `packages/argus-sentinel/argus_sentinel/research/generator.py`).
