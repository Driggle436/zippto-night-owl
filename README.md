# Zippto Night Owl: Are Late-Night Orders Making or Losing Money?

**India AI Open â€” Round 2 Data Analyst (Gen AI) Build Challenge**  
Author: **Piyush Kumar** ([Driggle436](https://github.com/Driggle436))

## Executive Answer in Three Lines
1. **Late-night orders lose money today:** **-â‚¹21.52/order** (**-â‚¹6,31,513** over 8 weeks; ~â‚¹41.0L annualized burn) because too few orders share the â‚¹2,300/store-night fixed store cost, even though every city earns **+â‚¹48â€“â‚¹50/order** in positive variable margin before store costs.
2. **Free delivery burned margin and faded:** The â‚¹0 waiver lifted night orders/user by **+14.85%** over 8 weeks (`p = 1.66e-10`), but lift faded from **+36.57%** (Week 9) to **-0.03%** (Week 16), night conversion stayed flat (`p = 0.377`), variable margin/user fell **-30.96%** (size-adjusted burn **â‚¹2,63,248**), and combined Day + Night variable margin (CUPED) was still **-â‚¹6.26/user** (`p = 0.021`).
3. **Recommendation:** Reinstate the **â‚¹25** night fee immediately, **keep Bengaluru** open (`+â‚¹7.90` to `+â‚¹9.17`/order), place **Mumbai on a 4-week retention trial** (`-â‚¹0.74` at 8-week control rate; `+â‚¹3.97` at Week 16 rate), and **pause Gurugram & Hyderabad** nights (83.8% of total night losses). Estimated 8-week Night CM swings from **-â‚¹6.32L** to **+â‚¹0.69Lâ€“+â‚¹1.25L** (break-even buffer: **6.3%** demand drop below control rate).

| Deliverable | Location |
| :--- | :--- |
| **Report & 1-Page CFO Memo (M6)** | `docs/Zippto_Night_Owl_Report.pdf` *(CFO Memo on Page 2)* |
| **Live Public Dashboard (M5 + Bonus #3)** | [zippto-night-owl-y3dkdxjuhykrbddrqxf7s7.streamlit.app](https://zippto-night-owl-y3dkdxjuhykrbddrqxf7s7.streamlit.app/) |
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