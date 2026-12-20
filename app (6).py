import re
from io import StringIO
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from Bio.SeqUtils.ProtParam import ProteinAnalysis

# ==================== PAGE CONFIGURATION ====================
st.set_page_config(
    page_title="PeptiGuard: Peptide Stability Simulator",
    page_icon="🧬",
    layout="wide",
)

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
STABLE_SERUM_AA = set("EAIL")   # Enriched in longer serum half-life peptides (PlifePred)
LABILE_SERUM_AA = set("YFGH")   # Enriched in shorter serum half-life peptides (PlifePred)

DEFAULT_PEPTIDES = """TFFYGGSRGKRNNFKTEEY
SLKP
CAQK
CCAQK
SHAVS
YGGFL
YGGFM
YR
RGDYK
PFVYLI
"""

# ==================== HELPER FUNCTIONS ====================
def clean_sequence(raw: str):
    """Clean a raw peptide string to pure canonical L-amino acids."""
    seq = str(raw).strip().strip('"').strip("'")
    if not seq or seq.startswith(">"):
        return None
    if "_" in seq and not any(c in seq for c in "()-[]"):
        parts = seq.split("_")
        if set(parts[-1].upper()).issubset(VALID_AA):
            seq = parts[-1]
    core = re.sub(r"^(Ac|H)-", "", seq, flags=re.I)
    core = re.sub(r"-(NH\d*|OH|amide)$", "", core, flags=re.I)
    if re.search(r"[-()\[\]]", core) or any(c.islower() for c in core):
        return None
    core = core.upper()
    return core if len(core) >= 2 and set(core).issubset(VALID_AA) else None


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -20, 20))))


def analyze_peptide(raw_seq: str, seq: str) -> dict:
    """Compute physicochemical properties, GI stability, and Serum stability."""
    L = len(seq)
    pa = ProteinAnalysis(seq)
    mw = round(pa.molecular_weight(), 2)
    pki = round(pa.isoelectric_point(), 3)
    gravy = round(pa.gravy(), 3)
    instab_idx = round(pa.instability_index(), 2)
    charge_74 = round(pa.charge_at_pH(7.4), 2)

    # Cleavage site analysis
    pepsin_sites = [m.start() for m in re.finditer(r"[FWYL](?!P)", seq)]
    trypsin_sites = [m.start() for m in re.finditer(r"[KR](?!P)", seq)]
    proline_ratio = seq.count("P") / L
    cys_ratio = seq.count("C") / L
    stable_aa_ratio = sum(aa in STABLE_SERUM_AA for aa in seq) / L
    labile_aa_ratio = sum(aa in LABILE_SERUM_AA for aa in seq) / L
    n_term_labile = int(seq[0] in "KRWFY")
    c_term_labile = int(seq[-1] in "KR")

    # Score 1: GI Tract Stability Score (0 to 1)
    gi_logit = (
        1.45
        - 0.45 * len(pepsin_sites)
        - 0.40 * len(trypsin_sites)
        + 3.5 * proline_ratio
        + 1.5 * cys_ratio
        - 0.04 * max(0, L - 15)
        + (0.5 if mw < 3000 else -1.0)
    )
    gi_score = round(sigmoid(gi_logit), 4)

    # Score 2: Serum (Blood) Stability Score (0 to 1)
    serum_logit = (
        0.65
        + 2.4 * stable_aa_ratio
        - 2.2 * labile_aa_ratio
        + 2.2 * proline_ratio
        + 2.0 * cys_ratio
        - 0.55 * n_term_labile
        - 0.45 * c_term_labile
        - 0.015 * max(0, instab_idx - 40)
    )
    serum_score = round(sigmoid(serum_logit), 4)

    # Overall Combined Stability Score (0 to 100%)
    overall_score = round(((gi_score + serum_score) / 2.0) * 100, 1)

    if gi_score >= 0.6 and serum_score >= 0.6:
        status = "High Stability"
    elif gi_score >= 0.45 or serum_score >= 0.45:
        status = "Moderate Stability"
    else:
        status = "Unstable / High Degradation Risk"

    return {
        "Sequence": seq,
        "Length": L,
        "MW (Da)": mw,
        "pKI (pI)": pki,
        "GI_Stability_Score": gi_score,
        "Serum_Stability_Score": serum_score,
        "Overall_Stability_%": overall_score,
        "Status": status,
        "Pepsin_Cuts": len(pepsin_sites),
        "Trypsin_Cuts": len(trypsin_sites),
        "Instability_Index": instab_idx,
        "GRAVY": gravy,
        "NetCharge_pH7.4": charge_74,
        "Pepsin_Pos": pepsin_sites,
        "Trypsin_Pos": trypsin_sites,
        "N_Term_Labile": n_term_labile,
        "C_Term_Labile": c_term_labile,
    }


def make_degradation_animation(row: pd.Series) -> go.Figure:
    """Build an interactive animated Plotly figure showing peptide chain stability over time."""
    seq = row["Sequence"]
    L = len(seq)
    gi_s = row["GI_Stability_Score"]
    serum_s = row["Serum_Stability_Score"]
    cut_positions = set(row["Pepsin_Pos"]) | set(row["Trypsin_Pos"])

    # Timepoints from 0 to 120 minutes
    times = [0, 15, 30, 60, 90, 120]
    decay_rate = max(0.002, (1.0 - (gi_s + serum_score_safe(serum_s)) / 2.0) * 0.035)
    intact_pcts = [round(100.0 * np.exp(-decay_rate * t), 1) for t in times]

    # Residue positions along x-axis
    xs = np.arange(L)
    ys = np.zeros(L)
    colors = []
    labels = []
    for i, aa in enumerate(seq):
        if i in row["Pepsin_Pos"]:
            colors.append("#e74c3c")  # Red = Pepsin cut site
            labels.append(f"{aa}{i+1} (Pepsin cut)")
        elif i in row["Trypsin_Pos"]:
            colors.append("#f39c12")  # Orange = Trypsin cut site
            labels.append(f"{aa}{i+1} (Trypsin cut)")
        elif aa == "P":
            colors.append("#3498db")  # Blue = Proline shield
            labels.append(f"{aa}{i+1} (Proline shield)")
        elif aa == "C":
            colors.append("#9b59b6")  # Purple = Cysteine rigidifier
            labels.append(f"{aa}{i+1} (Cysteine)")
        else:
            colors.append("#2ecc71")  # Green = Stable residue
            labels.append(f"{aa}{i+1} (Stable)")

    frames = []
    rng = np.random.default_rng(42)
    for step, (t, pct) in enumerate(zip(times, intact_pcts)):
        # Animate gentle thermal drift and cleavage separation proportional to degradation
        frag_shift = (100.0 - pct) / 100.0
        cur_y = ys + np.sin(xs * 0.9 + step * 0.8) * (0.25 + frag_shift * 1.4)
        cur_x = xs.astype(float).copy()
        for i in range(L):
            if i in cut_positions and frag_shift > 0.1:
                cur_x[i:] += frag_shift * 0.35
                cur_y[i] += frag_shift * 0.6 * (1 if i % 2 == 0 else -1)

        frames.append(
            go.Frame(
                data=[
                    go.Scatter(
                        x=cur_x,
                        y=cur_y,
                        mode="markers+text+lines",
                        text=list(seq),
                        textposition="middle center",
                        textfont=dict(color="white", size=12, family="monospace"),
                        hovertext=labels,
                        hoverinfo="text",
                        line=dict(color="#95a5a6", width=2, dash="dot" if frag_shift > 0.25 else "solid"),
                        marker=dict(size=30, color=colors, line=dict(width=2, color="white")),
                    )
                ],
                name=f"{t} min",
                layout=go.Layout(
                    title_text=f"Animated Stability Simulation: {seq} — t = {t} min ({pct:.1f}% Intact Remaining)"
                ),
            )
        )

    fig = go.Figure(
        data=frames[0].data,
        layout=go.Layout(
            title=f"Animated Stability Simulation: {seq} — t = 0 min (100.0% Intact Remaining)",
            xaxis=dict(visible=False, range=[-1, L + 3.5]),
            yaxis=dict(visible=False, range=[-2.8, 2.8]),
            height=300,
            margin=dict(l=15, r=15, t=55, b=15),
            updatemenus=[
                dict(
                    type="buttons",
                    showactive=False,
                    y=-0.12,
                    x=0.0,
                    xanchor="left",
                    buttons=[
                        dict(
                            label="▶ Play Animation",
                            method="animate",
                            args=[None, {"frame": {"duration": 650, "redraw": True}, "fromcurrent": True}],
                        ),
                        dict(
                            label="⏸ Pause",
                            method="animate",
                            args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                        ),
                    ],
                )
            ],
            sliders=[
                dict(
                    active=0,
                    y=-0.05,
                    x=0.28,
                    len=0.70,
                    currentvalue={"prefix": "Time: "},
                    steps=[
                        dict(
                            args=[[f.name], {"frame": {"duration": 300, "redraw": True}, "mode": "immediate"}],
                            label=f.name,
                            method="animate",
                        )
                        for f in frames
                    ],
                )
            ],
        ),
        frames=frames,
    )
    return fig


def serum_score_safe(val):
    return float(np.clip(val, 0.0, 1.0))


def parse_peptides(raw_lines):
    rows, skipped, seen = [], [], set()
    for line in raw_lines:
        raw = str(line).strip()
        if not raw or raw.startswith(">"):
            continue
        cleaned = clean_sequence(raw)
        if cleaned:
            if cleaned not in seen:
                seen.add(cleaned)
                rows.append(analyze_peptide(raw, cleaned))
        else:
            skipped.append(raw)
    return pd.DataFrame(rows), skipped


# ==================== APP HEADER & SUMMARY ====================
st.title("🧬 PeptiGuard — Peptide Stability & Degradation Simulator")
st.markdown(
    """
    **Tool Summary:** **PeptiGuard** screens peptide lists for **Gastrointestinal (GI) Stability** and **Serum (Blood) Stability**,
    calculates core physicochemical properties (**Length**, **Molecular Weight [MW]**, and **Isoelectric Point [pKI / pI]**),
    and lets you **click into any peptide** to play an interactive residue-level degradation animation alongside its stability metrics.
    """
)

# ==================== SIDEBAR INPUTS ====================
with st.sidebar:
    st.header("1. Upload or Paste Peptides")
    mode = st.radio("Input method:", ["Paste Peptide List", "Upload File (.csv / .txt / .fasta)"])
    raw_input = []

    if mode == "Paste Peptide List":
        txt = st.text_area("One peptide sequence per line:", value=DEFAULT_PEPTIDES, height=220)
        raw_input = txt.splitlines()
    else:
        up = st.file_uploader("Choose peptide file", type=["csv", "txt", "fasta", "fa"])
        if up is not None:
            if up.name.endswith(".csv"):
                df_up = pd.read_csv(up)
                col = next(
                    (c for c in df_up.columns if c.lower().strip() in ["sequence", "cleaned_sequence", "peptide", "seq"]),
                    df_up.columns[0],
                )
                raw_input = df_up[col].dropna().tolist()
            else:
                raw_input = StringIO(up.getvalue().decode("utf-8", errors="ignore")).read().splitlines()

    st.markdown("---")
    st.caption("Legend for Animation Colors:")
    st.markdown("🟢 Stable residue  |  🔵 Proline shield  |  🟣 Cysteine  |  🟠 Trypsin cut  |  🔴 Pepsin cut")

if not raw_input:
    st.info("Paste sequences or upload a `.csv`/`.txt`/`.fasta` file in the sidebar to begin.")
    st.stop()

df_all, skipped = parse_peptides(raw_input)
if df_all.empty:
    st.error("No valid canonical L-amino acid sequences found.")
    st.stop()

df_all = df_all.sort_values(by="Overall_Stability_%", ascending=False).reset_index(drop=True)

# ==================== KPI SUMMARY BAR ====================
k1, k2, k3, k4 = st.columns(4)
k1.metric("Unique Peptides Analyzed", len(df_all))
k2.metric("High Stability Count", int((df_all["Status"] == "High Stability").sum()))
k3.metric("Avg GI Stability Score", f"{df_all['GI_Stability_Score'].mean():.3f}")
k4.metric("Avg Serum Stability Score", f"{df_all['Serum_Stability_Score'].mean():.3f}")

if skipped:
    st.caption(f"Skipped {len(skipped)} non-canonical or modified entries.")

# ==================== RESULTS TABLE (CLICK TO SELECT ROW) ====================
display_cols = [
    "Sequence", "Length", "MW (Da)", "pKI (pI)",
    "GI_Stability_Score", "Serum_Stability_Score", "Overall_Stability_%", "Status"
]
st.subheader("📋 Stability Results Table (Click any row to inspect & animate)")
selection = st.dataframe(
    df_all[display_cols],
    width="stretch",
    on_select="rerun",
    selection_mode="single-row",
    hide_index=True,
)

# CSV Download Button
export_cols = display_cols + ["Pepsin_Cuts", "Trypsin_Cuts", "Instability_Index", "GRAVY", "NetCharge_pH7.4"]
csv_data = df_all[export_cols].to_csv(index=False).encode("utf-8")
st.download_button(
    label="⬇️ Download Stability Table (.csv)",
    data=csv_data,
    file_name="peptiguard_stability_results.csv",
    mime="text/csv",
    type="primary",
)

# ==================== CLICKED PEPTIDE INSPECTOR + ANIMATION ====================
selected_rows = selection.selection.rows if selection and selection.selection else []
selected_idx = selected_rows[0] if selected_rows else 0
selected_row = df_all.iloc[selected_idx]

st.markdown("---")
st.subheader(f"🔬 Detailed View & Stability Animation: `{selected_row['Sequence']}`")

left_col, right_col = st.columns([1.0, 1.5])
with left_col:
    st.markdown(f"**Status:** `{selected_row['Status']}`")
    m1, m2 = st.columns(2)
    m1.metric("Length", f"{selected_row['Length']} aa")
    m2.metric("MW", f"{selected_row['MW (Da)']} Da")
    m3, m4 = st.columns(2)
    m3.metric("pKI (pI)", f"{selected_row['pKI (pI)']}")
    m4.metric("Overall Score", f"{selected_row['Overall_Stability_%']}%")
    m5, m6 = st.columns(2)
    m5.metric("GI Stability", f"{selected_row['GI_Stability_Score']:.3f}")
    m6.metric("Serum Stability", f"{selected_row['Serum_Stability_Score']:.3f}")
    st.markdown(
        f"""
        * **Pepsin Cut Sites (Stomach):** `{selected_row['Pepsin_Cuts']}`
        * **Trypsin Cut Sites (Intestine):** `{selected_row['Trypsin_Cuts']}`
        * **N-Terminal Labile Flag:** `{"Yes" if selected_row['N_Term_Labile'] else "No"}`
        * **C-Terminal Labile Flag:** `{"Yes" if selected_row['C_Term_Labile'] else "No"}`
        * **Instability Index:** `{selected_row['Instability_Index']}`
        """
    )

with right_col:
    st.plotly_chart(make_degradation_animation(selected_row), width="stretch")

# ==================== OVERVIEW CHARTS ====================
st.subheader("📊 Library-Wide Stability Overview")
c_left, c_right = st.columns(2)
with c_left:
    fig_scatter = px.scatter(
        df_all,
        x="GI_Stability_Score",
        y="Serum_Stability_Score",
        color="Status",
        size="MW (Da)",
        hover_data=["Sequence", "Length", "pKI (pI)", "Overall_Stability_%"],
        title="GI Stability vs. Serum Stability Map",
    )
    st.plotly_chart(fig_scatter, width="stretch")

with c_right:
    fig_bar = px.bar(
        df_all.head(min(15, len(df_all))),
        x="Sequence",
        y=["GI_Stability_Score", "Serum_Stability_Score"],
        barmode="group",
        title="Top 15 Peptides: GI vs. Serum Stability Scores",
    )
    st.plotly_chart(fig_bar, width="stretch")
