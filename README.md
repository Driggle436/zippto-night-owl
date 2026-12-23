# Zippto Night Owl: Are Late-Night Orders Making or Losing Money?

**India AI Open — Round 2 Data Analyst (Gen AI) Build Challenge**  
Author: **Piyush Kumar** ([Driggle436](https://github.com/Driggle436))

## Executive Answer in Three Lines
1. **Late-night orders lose money today:** **-₹21.52/order** (**-₹6,31,513** over 8 weeks; ~₹41.0L annualized burn) because too few orders share the ₹2,300/store-night fixed store cost, even though every city earns **+₹48–₹50/order** in positive variable margin before store costs.
2. **Free delivery burned margin and faded:** The ₹0 waiver lifted night orders/user by **+14.85%** over 8 weeks (`p = 1.66e-10`), but lift faded from **+36.57%** (Week 9) to **-0.03%** (Week 16), night conversion stayed flat (`p = 0.377`), variable margin/user fell **-30.96%** (size-adjusted burn **₹2,63,248**), and combined Day + Night variable margin (CUPED) was still **-₹6.26/user** (`p = 0.021`).
3. **Recommendation:** Reinstate the **₹25** night fee immediately, **keep Bengaluru** open (`+₹7.90` to `+₹9.17`/order), place **Mumbai on a 4-week retention trial** (`-₹0.74` at 8-week control rate; `+₹3.97` at Week 16 rate), and **pause Gurugram & Hyderabad** nights (83.8% of total night losses). Estimated 8-week Night CM swings from **-₹6.32L** to **+₹0.69L–+₹1.25L** (break-even buffer: **6.3%** demand drop below control rate).

| Deliverable | Location |
| :--- | :--- |
| **Report & 1-Page CFO Memo (M6)** | `docs/Zippto_Night_Owl_Report.pdf` *(CFO Memo on Page 2)* |
| **Live Public Dashboard (M5 + Bonus #3)** | *[Will be added on Streamlit Cloud deployment]* |
| **12 Business Questions SQL (M3)** | [`sql/answers_12.sql`](sql/answers_12.sql) |
| **AI Judgment & Verification Log (M7)** | [`ai_log.md`](ai_log.md) |
| **Automated Verification Checks** | [`tests/test_checks.py`](tests/test_checks.py) |

---

## Quick Start (Local)

Requires Python 3.12+.

```powershell
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py