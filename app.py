import os
import re
from io import StringIO
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from Bio.SeqUtils.ProtParam import ProteinAnalysis

# ==================== PAGE CONFIGURATION ====================
ICON_FILE = "image_4740be.jpg"
page_icon = ICON_FILE if os.path.exists(ICON_FILE) else "🧬"

st.set_page_config(
    page_title="PeptiGuard: Peptide Stability Simulator",
    page_icon=page_icon,
    layout="wide",
)

# ==================== THEME TOGGLE (WHITE/BLACK) ====================
with st.sidebar:
    if os.path.exists(ICON_FILE):
        st.image(ICON_FILE, width=90)
    st.title("PeptiGuard")
    theme_choice = st.radio(
        "Display Theme:",
        ["White Background (Black Font)", "Black Background (White Font)"],
        index=0,
    )
    is_dark = theme_choice.startswith("Black")

if is_dark:
    bg_color = "#0E1117"
    card_bg = "#1A1D24"
    font_color = "#FFFFFF"
    grid_color = "#2C313A"
    plotly_template = "plotly_dark"
else:
    bg_color = "#FFFFFF"
    card_bg = "#F7F9FC"
    font_color = "#000000"
    grid_color = "#E2E8F0"
    plotly_template = "plotly_white"

st.markdown(
    f"""
    <style>
        .stApp {{
            background-color: {bg_color};
            color: {font_color};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {card_bg};
            color: {font_color};
        }}
        h1, h2, h3, h4, h5, h6, p, label, span, div, li {{
            color: {font_color};
        }}
        div[data-testid="stMetricValue"], div[data-testid="stMetricLabel"] {{
            color: {font_color};
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ==================== CONSTANTS ====================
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


def serum_score_safe(val):
    return float(np.clip(val, 0.0, 1.0))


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


def make_degradation_animation_24h(row: pd.Series) -> go.Figure:
    """Animation 1: 24-hour residue-level chain stability & cleavage simulation."""
    seq = row["Sequence"]
    L = len(seq)
    gi_s = row["GI_Stability_Score"]
    serum_s = row["Serum_Stability_Score"]
    cut_positions = set(row["Pepsin_Pos"]) | set(row["Trypsin_Pos"])

    # 24-hour timepoints (0 to 24 hr)
    hours = [0, 1, 2, 4, 6, 8, 12, 16, 20, 24]
    # Exponential decay scaled over 24 hours based on combined stability
    decay_k = max(0.008, (1.0 - (gi_s + serum_score_safe(serum_s)) / 2.0) * 0.22)
    intact_pcts = [round(100.0 * np.exp(-decay_k * h), 1) for h in hours]

    xs = np.arange(L)
    ys = np.zeros(L)
    colors, labels = [], []
    for i, aa in enumerate(seq):
        if i in row["Pepsin_Pos"]:
            colors.append("#e74c3c")
            labels.append(f"{aa}{i+1} (Pepsin cut)")
        elif i in row["Trypsin_Pos"]:
            colors.append("#f39c12")
            labels.append(f"{aa}{i+1} (Trypsin cut)")
        elif aa == "P":
            colors.append("#3498db")
            labels.append(f"{aa}{i+1} (Proline shield)")
        elif aa == "C":
            colors.append("#9b59b6")
            labels.append(f"{aa}{i+1} (Cysteine)")
        else:
            colors.append("#2ecc71")
            labels.append(f"{aa}{i+1} (Stable)")

    frames = []
    for step, (h, pct) in enumerate(zip(hours, intact_pcts)):
        frag_shift = (100.0 - pct) / 100.0
        cur_y = ys + np.sin(xs * 0.9 + step * 0.8) * (0.25 + frag_shift * 1.45)
        cur_x = xs.astype(float).copy()
        for i in range(L):
            if i in cut_positions and frag_shift > 0.08:
                cur_x[i:] += frag_shift * 0.35
                cur_y[i] += frag_shift * 0.65 * (1 if i % 2 == 0 else -1)

        frames.append(
            go.Frame(
                data=[
                    go.Scatter(
                        x=cur_x,
                        y=cur_y,
                        mode="markers+text+lines",
                        text=list(seq),
                        textposition="middle center",
                        textfont=dict(color="#FFFFFF", size=12, family="monospace"),
                        hovertext=labels,
                        hoverinfo="text",
                        line=dict(color="#95a5a6", width=2, dash="dot" if frag_shift > 0.25 else "solid"),
                        marker=dict(size=30, color=colors, line=dict(width=2, color=font_color)),
                    )
                ],
                name=f"{h} hr",
                layout=go.Layout(
                    title_text=f"1. 24-Hour Chain Stability: {seq} — t = {h} hr ({pct:.1f}% Intact Remaining)"
                ),
            )
        )

    fig = go.Figure(
        data=frames[0].data,
        layout=go.Layout(
            template=plotly_template,
            paper_bgcolor=bg_color,
            plot_bgcolor=bg_color,
            font=dict(color=font_color),
            title=f"1. 24-Hour Chain Stability: {seq} — t = 0 hr (100.0% Intact Remaining)",
            xaxis=dict(visible=False, range=[-1, L + 3.8]),
            yaxis=dict(visible=False, range=[-2.8, 2.8]),
            height=330,
            margin=dict(l=15, r=15, t=55, b=20),
            updatemenus=[
                dict(
                    type="buttons",
                    showactive=False,
                    y=-0.12,
                    x=0.0,
                    xanchor="left",
                    font=dict(color=font_color),
                    bgcolor=card_bg,
                    buttons=[
                        dict(
                            label="▶ Play 24h",
                            method="animate",
                            args=[None, {"frame": {"duration": 550, "redraw": True}, "fromcurrent": True}],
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
                    x=0.25,
                    len=0.72,
                    currentvalue={"prefix": "Time: ", "font": {"color": font_color}},
                    font=dict(color=font_color),
                    steps=[
                        dict(
                            args=[[f.name], {"frame": {"duration": 250, "redraw": True}, "mode": "immediate"}],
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


def make_kinetic_decay_animation_24h(row: pd.Series) -> go.Figure:
    """Animation 2: 24-hour animated kinetic survival curves (GI vs. Serum vs. Combined)."""
    seq = row["Sequence"]
    gi_s = row["GI_Stability_Score"]
    serum_s = serum_score_safe(row["Serum_Stability_Score"])

    hours = np.array([0, 1, 2, 4, 6, 8, 12, 16, 20, 24], dtype=float)
    k_gi = max(0.005, (1.0 - gi_s) * 0.25)
    k_serum = max(0.005, (1.0 - serum_s) * 0.20)
    k_comb = max(0.008, (k_gi + k_serum) / 2.0)

    gi_curve = np.round(100.0 * np.exp(-k_gi * hours), 1)
    serum_curve = np.round(100.0 * np.exp(-k_serum * hours), 1)
    comb_curve = np.round(100.0 * np.exp(-k_comb * hours), 1)

    frames = []
    for idx in range(1, len(hours) + 1):
        h_now = int(hours[idx - 1])
        frames.append(
            go.Frame(
                data=[
                    go.Scatter(x=hours[:idx], y=gi_curve[:idx], mode="lines+markers", name="GI Tract (%)", line=dict(color="#3498db", width=3)),
                    go.Scatter(x=hours[:idx], y=serum_curve[:idx], mode="lines+markers", name="Serum Blood (%)", line=dict(color="#2ecc71", width=3)),
                    go.Scatter(x=hours[:idx], y=comb_curve[:idx], mode="lines+markers", name="Combined (%)", line=dict(color="#e67e22", width=3, dash="dash")),
                ],
                name=f"{h_now} hr",
                layout=go.Layout(
                    title_text=f"2. 24-Hour Survival Kinetics: {seq} (t = {h_now} hr)"
                ),
            )
        )

    fig = go.Figure(
        data=frames[0].data,
        layout=go.Layout(
            template=plotly_template,
            paper_bgcolor=bg_color,
            plot_bgcolor=bg_color,
            font=dict(color=font_color),
            title=f"2. 24-Hour Survival Kinetics: {seq} (t = 0 hr)",
            xaxis=dict(title="Time (Hours)", range=[0, 24.8], gridcolor=grid_color, color=font_color),
            yaxis=dict(title="Intact Peptide Remaining (%)", range=[0, 108], gridcolor=grid_color, color=font_color),
            height=330,
            margin=dict(l=45, r=20, t=55, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color=font_color)),
            updatemenus=[
                dict(
                    type="buttons",
                    showactive=False,
                    y=-0.22,
                    x=0.0,
                    xanchor="left",
                    font=dict(color=font_color),
                    bgcolor=card_bg,
                    buttons=[
                        dict(
                            label="▶ Play Curves",
                            method="animate",
                            args=[None, {"frame": {"duration": 450, "redraw": True}, "fromcurrent": True}],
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
                    y=-0.16,
                    x=0.25,
                    len=0.72,
                    currentvalue={"prefix": "Time: ", "font": {"color": font_color}},
                    font=dict(color=font_color),
                    steps=[
                        dict(
                            args=[[f.name], {"frame": {"duration": 200, "redraw": True}, "mode": "immediate"}],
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
h_col1, h_col2 = st.columns([0.1, 0.9])
with h_col1:
    if os.path.exists(ICON_FILE):
        st.image(ICON_FILE, width=80)
    else:
        st.markdown("# 🧬")
with h_col2:
    st.title("PeptiGuard — 24-Hour Peptide Stability Simulator")
    st.markdown(
        """
        **Tool Summary:** **PeptiGuard** screens peptide lists for **Gastrointestinal (GI) Stability** and **Serum (Blood) Stability**,
        calculates **Length**, **Molecular Weight (MW)**, and **Isoelectric Point (pKI / pI)**, and lets you **click into any peptide**
        to view two synchronized **24-hour stability animations** (chain degradation & kinetic survival curves).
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
    st.caption("Residue Color Key:")
    st.markdown("🟢 Stable | 🔵 Proline shield | 🟣 Cysteine | 🟠 Trypsin cut | 🔴 Pepsin cut")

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

export_cols = display_cols + ["Pepsin_Cuts", "Trypsin_Cuts", "Instability_Index", "GRAVY", "NetCharge_pH7.4"]
csv_data = df_all[export_cols].to_csv(index=False).encode("utf-8")
st.download_button(
    label="⬇️ Download Stability Table (.csv)",
    data=csv_data,
    file_name="peptiguard_stability_results.csv",
    mime="text/csv",
    type="primary",
)

# ==================== CLICKED PEPTIDE INSPECTOR + TWO 24H ANIMATIONS ====================
selected_rows = selection.selection.rows if selection and selection.selection else []
selected_idx = selected_rows[0] if selected_rows else 0
selected_row = df_all.iloc[selected_idx]

st.markdown("---")
st.subheader(f"🔬 Detailed View & 24-Hour Animations: `{selected_row['Sequence']}`")

m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Length", f"{selected_row['Length']} aa")
m2.metric("MW", f"{selected_row['MW (Da)']} Da")
m3.metric("pKI (pI)", f"{selected_row['pKI (pI)']}")
m4.metric("GI Stability", f"{selected_row['GI_Stability_Score']:.3f}")
m5.metric("Serum Stability", f"{selected_row['Serum_Stability_Score']:.3f}")
m6.metric("Overall Score", f"{selected_row['Overall_Stability_%']}%")

st.markdown(
    f"**Status:** `{selected_row['Status']}` &nbsp;|&nbsp; "
    f"**Pepsin Cuts:** `{selected_row['Pepsin_Cuts']}` &nbsp;|&nbsp; "
    f"**Trypsin Cuts:** `{selected_row['Trypsin_Cuts']}` &nbsp;|&nbsp; "
    f"**N-Term Labile:** `{'Yes' if selected_row['N_Term_Labile'] else 'No'}` &nbsp;|&nbsp; "
    f"**C-Term Labile:** `{'Yes' if selected_row['C_Term_Labile'] else 'No'}` &nbsp;|&nbsp; "
    f"**Instability Index:** `{selected_row['Instability_Index']}`"
)

# Two 24-hour animations side-by-side
anim_col1, anim_col2 = st.columns(2)
with anim_col1:
    st.plotly_chart(make_degradation_animation_24h(selected_row), width="stretch")
with anim_col2:
    st.plotly_chart(make_kinetic_decay_animation_24h(selected_row), width="stretch")

# ==================== OVERVIEW CHARTS (2x2 SIDE-BY-SIDE & UP-DOWN GRID) ====================
st.markdown("---")
st.subheader("📊 Library-Wide Stability Overview")

row1_left, row1_right = st.columns(2)
with row1_left:
    fig_scatter = px.scatter(
        df_all,
        x="GI_Stability_Score",
        y="Serum_Stability_Score",
        color="Status",
        size="MW (Da)",
        hover_data=["Sequence", "Length", "pKI (pI)", "Overall_Stability_%"],
        title="GI Stability vs. Serum Stability Map",
        template=plotly_template,
    )
    fig_scatter.update_layout(paper_bgcolor=bg_color, plot_bgcolor=bg_color, font=dict(color=font_color))
    st.plotly_chart(fig_scatter, width="stretch")

with row1_right:
    fig_bar = px.bar(
        df_all.head(min(15, len(df_all))),
        x="Sequence",
        y=["GI_Stability_Score", "Serum_Stability_Score"],
        barmode="group",
        title="Top 15 Peptides: GI vs. Serum Stability Scores",
        template=plotly_template,
    )
    fig_bar.update_layout(paper_bgcolor=bg_color, plot_bgcolor=bg_color, font=dict(color=font_color))
    st.plotly_chart(fig_bar, width="stretch")

row2_left, row2_right = st.columns(2)
with row2_left:
    fig_mw_pi = px.scatter(
        df_all,
        x="Length",
        y="pKI (pI)",
        color="Overall_Stability_%",
        size="MW (Da)",
        hover_data=["Sequence", "GI_Stability_Score", "Serum_Stability_Score"],
        title="Length vs. pKI (pI) Colored by Overall Stability",
        template=plotly_template,
    )
    fig_mw_pi.update_layout(paper_bgcolor=bg_color, plot_bgcolor=bg_color, font=dict(color=font_color))
    st.plotly_chart(fig_mw_pi, width="stretch")

with row2_right:
    melted = df_all.melt(
        id_vars=["Sequence"],
        value_vars=["GI_Stability_Score", "Serum_Stability_Score"],
        var_name="Stability_Type",
        value_name="Score",
    )
    fig_box = px.box(
        melted,
        x="Stability_Type",
        y="Score",
        color="Stability_Type",
        points="all",
        title="Distribution of GI & Serum Stability Scores",
        template=plotly_template,
    )
    fig_box.update_layout(paper_bgcolor=bg_color, plot_bgcolor=bg_color, font=dict(color=font_color))
    st.plotly_chart(fig_box, width="stretch")
