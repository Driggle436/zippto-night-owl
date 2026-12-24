import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;800&family=IBM+Plex+Sans:wght@400;600&display=swap');

.stApp, .stApp p, .stApp label { font-family: 'IBM Plex Sans', sans-serif; }
.stApp h1, .stApp h2, .stApp h3 {
  font-family: 'Bricolage Grotesque', sans-serif; letter-spacing: -0.01em;
}
.block-container { padding-top: 3.5rem; max-width: 1320px; }

.hero {
  background: #1B1F4A; border-radius: 14px; padding: 2rem 2.25rem;
  border-bottom: 5px solid #F2B544; margin-bottom: 1.25rem;
}
.stApp .hero h1 { color: #FFFFFF; font-size: 2.2rem; line-height: 1.15; padding: 0; }
.stApp .hero p { color: #DCE0FF; max-width: 75ch; margin: .8rem 0 0; }
.stApp .hero p.verdict { color: #FFD27A; font-size: 1.15rem; font-weight: 600; }

[data-testid="stMetric"] {
  background: #FFFFFF; border: 1px solid #E1E4F2; border-top: 3px solid #3B4CCA;
  border-radius: 8px; padding: .8rem .9rem;
}
[data-testid="stMetricValue"] { font-size: 1.5rem; font-weight: 600; }

.stTabs [data-baseweb="tab-list"] { gap: 1.5rem; border-bottom: 1px solid #E1E4F2; }
.stTabs [data-baseweb="tab"] { font-weight: 600; }
</style>
"""

HERO = """
<div class="hero">
  <h1>🦉 Zippto Night Owl: should late-night delivery stay open?</h1>
  <p class="verdict">Restore the ₹25 night fee now. Keep Bengaluru open, treat Mumbai as
  borderline, and close or restructure night service in Gurugram and Hyderabad unless
  store costs or demand change.</p>
  <p>Night orders earn ₹48.71 before fixed store cost but lose ₹21.52 per order after it.
  The order lift from free delivery fell from 36.57% in week 9 to about zero in week 16.</p>
</div>
"""


def apply():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(HERO, unsafe_allow_html=True)import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;800&family=IBM+Plex+Sans:wght@400;600&display=swap');

.stApp, .stApp p, .stApp label { font-family: 'IBM Plex Sans', sans-serif; }
.stApp h1, .stApp h2, .stApp h3 {
  font-family: 'Bricolage Grotesque', sans-serif; letter-spacing: -0.01em;
}
.block-container { padding-top: 3.5rem; max-width: 1320px; }

.hero {
  background: #1B1F4A; border-radius: 14px; padding: 2rem 2.25rem;
  border-bottom: 5px solid #F2B544; margin-bottom: 1.25rem;
}
.stApp .hero h1 { color: #FFFFFF; font-size: 2.2rem; line-height: 1.15; padding: 0; }
.stApp .hero p { color: #DCE0FF; max-width: 75ch; margin: .8rem 0 0; }
.stApp .hero p.verdict { color: #FFD27A; font-size: 1.15rem; font-weight: 600; }

[data-testid="stMetric"] {
  background: #FFFFFF; border: 1px solid #E1E4F2; border-top: 3px solid #3B4CCA;
  border-radius: 8px; padding: .8rem .9rem;
}
[data-testid="stMetricValue"] { font-size: 1.5rem; font-weight: 600; }

.stTabs [data-baseweb="tab-list"] { gap: 1.5rem; border-bottom: 1px solid #E1E4F2; }
.stTabs [data-baseweb="tab"] { font-weight: 600; }
</style>
"""

HERO = """
<div class="hero">
  <h1>🦉 Zippto Night Owl: should late-night delivery stay open?</h1>
  <p class="verdict">Restore the ₹25 night fee now. Keep Bengaluru open, treat Mumbai as
  borderline, and close or restructure night service in Gurugram and Hyderabad unless
  store costs or demand change.</p>
  <p>Night orders earn ₹48.71 before fixed store cost but lose ₹21.52 per order after it.
  The order lift from free delivery fell from 36.57% in week 9 to about zero in week 16.</p>
</div>
"""


def apply():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(HERO, unsafe_allow_html=True)