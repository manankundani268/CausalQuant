import streamlit as st

from causalquant.reporting import load_ledger, read_verdicts, summary

st.set_page_config(page_title="CausalQuant", layout="wide")
st.title("CausalQuant: honest evaluation dashboard")

ledger = load_ledger("ledger/trials.csv")
verdicts = read_verdicts("ledger")
stats = summary(ledger)

if verdicts["line"].str.contains(r"\bPASS\b", regex=True).any():
    st.warning("A run reported PASS. Check the file, and treat it as a hint to replicate.")
else:
    st.error("NO EDGE in any pre-registered run so far. Every run failed its own pass rule.")

c1, c2, c3 = st.columns(3)
c1.metric("Ledger trials", stats["n_trials"])
c2.metric("Best Sharpe after costs", f"{stats['best_sharpe']:.3f}")
c3.metric("Median Sharpe after costs", f"{stats['median_sharpe']:.3f}")

st.subheader("Verdict lines from saved outputs")
st.dataframe(verdicts, use_container_width=True)

st.subheader("Sharpe after costs by trial")
st.bar_chart(ledger.set_index("trial")["sharpe_after_costs"])

st.subheader("Trial ledger")
st.dataframe(ledger, use_container_width=True)
st.caption("Benchmarks and bootstrap intervals are in each ledger/*_output.txt file.")
