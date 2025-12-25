
import io
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.preprocessing import StandardScaler

APP_NAME = "Aliona Field Coupling Studio — Optics + Manufacturing"
APP_VERSION = "v1.0"

def read_any_table(uploaded_file) -> pd.DataFrame:
    name = (uploaded_file.name or "").lower()
    raw = uploaded_file.read()
    uploaded_file.seek(0)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(uploaded_file)

    try:
        text = raw.decode("utf-8", errors="ignore")
    except Exception:
        text = None

    if text is not None:
        buf = io.StringIO(text)
        try:
            return pd.read_csv(buf, sep=None, engine="python")
        except Exception:
            for sep in [",", "\t", ";", "|"]:
                try:
                    buf2 = io.StringIO(text)
                    df = pd.read_csv(buf2, sep=sep)
                    if df.shape[1] >= 2:
                        return df
                except Exception:
                    continue
    return pd.read_csv(uploaded_file)

def coerce_time_axis(df: pd.DataFrame, time_col: Optional[str]) -> Tuple[pd.DataFrame, str]:
    df = df.copy()
    if time_col and time_col in df.columns:
        try:
            t = pd.to_datetime(df[time_col], errors="coerce")
            if t.notna().mean() > 0.8:
                df["_t"] = t
                df = df.sort_values("_t")
                df["_t_sec"] = (df["_t"] - df["_t"].iloc[0]).dt.total_seconds()
                return df, "_t_sec"
        except Exception:
            pass
        tnum = pd.to_numeric(df[time_col], errors="coerce")
        if tnum.notna().mean() > 0.8:
            df["_t_sec"] = tnum
            df = df.sort_values("_t_sec")
            return df, "_t_sec"
    df["_t_sec"] = np.arange(len(df), dtype=float)
    return df, "_t_sec"

def select_numeric_columns(df: pd.DataFrame, exclude: List[str]) -> List[str]:
    cols = []
    for c in df.columns:
        if c in exclude:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols

def rolling_instability(series: np.ndarray, win: int) -> Dict[str, np.ndarray]:
    x = np.asarray(series, dtype=float)
    if len(x) < max(10, win + 5):
        z = np.zeros(len(x))
        return {"z": z, "drift": z, "vol": z, "jerk": z}

    s = pd.Series(x)
    mu = s.rolling(win, min_periods=max(5, win//4)).mean()
    sd = s.rolling(win, min_periods=max(5, win//4)).std().replace(0, np.nan)

    z = ((s - mu) / sd).fillna(0.0).to_numpy()
    vol = (sd / (mu.abs() + 1e-9)).fillna(0.0).to_numpy()

    ew1 = s.ewm(span=max(10, win//2), adjust=False).mean()
    ew2 = s.ewm(span=max(30, win), adjust=False).mean()
    drift = (ew1 - ew2).fillna(0.0).to_numpy()

    dx = np.diff(x, prepend=x[0])
    ddx = np.diff(dx, prepend=dx[0])
    jerk = pd.Series(ddx).rolling(win, min_periods=max(5, win//4)).std().fillna(0.0).to_numpy()

    return {"z": z, "drift": drift, "vol": vol, "jerk": jerk}

def combine_instability(fingerprints: Dict[str, Dict[str, np.ndarray]], weights: Optional[Dict[str, float]]=None) -> np.ndarray:
    if weights is None:
        weights = {"z": 0.45, "drift": 0.25, "vol": 0.20, "jerk": 0.10}
    keys = list(next(iter(fingerprints.values())).keys())
    n = len(next(iter(fingerprints.values()))[keys[0]])
    comp = np.zeros(n, dtype=float)

    for sig, fp in fingerprints.items():
        for k, w in weights.items():
            v = fp[k]
            med = np.median(v)
            mad = np.median(np.abs(v - med)) + 1e-9
            v_norm = (v - med) / (1.4826 * mad)
            comp += w * np.abs(v_norm)

    comp /= max(1, len(fingerprints))
    comp = pd.Series(comp).ewm(span=20, adjust=False).mean().to_numpy()
    return comp

def earliest_failure_point(instability: np.ndarray, t: np.ndarray, thresh: float=3.0) -> Optional[float]:
    s = pd.Series(instability)
    above = (s > thresh).astype(int)
    run = above.rolling(30, min_periods=10).mean()
    idx = np.where(run.to_numpy() > 0.6)[0]
    if len(idx) == 0:
        return None
    return float(t[idx[0]])

def make_feature_matrix(df: pd.DataFrame, t_col: str, signals: List[str], win: int):
    t = df[t_col].to_numpy(dtype=float)
    fps = {}
    feats = []
    for s in signals:
        fp = rolling_instability(df[s].to_numpy(), win=win)
        fps[s] = fp
        feats.extend([fp["z"], fp["drift"], fp["vol"], fp["jerk"]])
    X = np.vstack(feats).T
    return t, X, fps

def distance_to_baseline(features_run: np.ndarray, features_base: np.ndarray) -> np.ndarray:
    scaler = StandardScaler(with_mean=True, with_std=True)
    scaler.fit(features_base)
    run_z = scaler.transform(features_run)
    d = np.sqrt((run_z**2).sum(axis=1))
    return d

def plot_timeseries(df: pd.DataFrame, t_col: str, cols: List[str], title: str):
    fig = go.Figure()
    t = df[t_col]
    for c in cols:
        fig.add_trace(go.Scatter(x=t, y=df[c], mode="lines", name=c))
    fig.update_layout(title=title, height=380, legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)

def plot_instability(t: np.ndarray, inst: np.ndarray, title: str, thresh: float, markers=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=inst, mode="lines", name="Composite instability"))
    fig.add_hline(y=thresh, line_dash="dash", annotation_text=f"Alert threshold ({thresh:.1f})", opacity=0.5)
    if markers:
        for x, label in markers:
            fig.add_vline(x=x, line_dash="dot", annotation_text=label, opacity=0.7)
    fig.update_layout(title=title, height=300, legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)

def export_report_zip(files: Dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, b in files.items():
            z.writestr(name, b)
    return buf.getvalue()

st.set_page_config(page_title=APP_NAME, layout="wide")
st.title(APP_NAME)
st.caption(f"{APP_VERSION} • Upload → Diagnose → Compare → Export")

with st.sidebar:
    vertical = st.radio("Choose a workflow", ["Optics / Photonics", "Advanced Manufacturing"], index=0)
    st.divider()
    win = st.slider("Rolling window (samples)", 30, 400, 120, 10)
    alert = st.slider("Alert threshold", 1.5, 6.0, 3.0, 0.1)

tabs = st.tabs(["Home (How to use)", "Upload & Diagnose", "Compare Runs", "Export"])

with tabs[0]:
    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        st.subheader("What this app does")
        st.write("""
Diagnose instability, locate where failure likely began, and compare runs against a known-good baseline.
Built for clarity: minimal clicks, readable outputs, and exportable reports.
""")
        st.subheader("What to upload")
        if vertical == "Optics / Photonics":
            st.markdown("""- timestamp or index  
- photodiode / intensity / camera metric  
- laser power (optional)  
- temperature, vibration (optional)""")
        else:
            st.markdown("""- timestamp or index  
- vibration RMS / bandpower  
- motor/spindle current  
- temperature  
- feed/speed/pressure setpoints""")
    with right:
        st.subheader("Examples (included)")
        import pathlib
        sample_path = pathlib.Path(__file__).parent / "sample_data"
        if vertical == "Optics / Photonics":
            df_bad = pd.read_csv(sample_path / "optics_bad_run.csv")
        else:
            df_bad = pd.read_csv(sample_path / "mfg_bad_run.csv")
        df_bad, tcol = coerce_time_axis(df_bad, "timestamp" if "timestamp" in df_bad.columns else None)
        num_cols = select_numeric_columns(df_bad, exclude=[tcol, "timestamp", "_t", "_t_sec"])
        sigs = num_cols[:min(4, len(num_cols))]
        plot_timeseries(df_bad, tcol, sigs, "Sample signals (bad run)")
        t, X, fps = make_feature_matrix(df_bad, tcol, sigs, win=win)
        inst = combine_instability(fps)
        onset = earliest_failure_point(inst, t, thresh=alert)
        markers = []
        if onset is not None:
            markers.append((onset, "Likely onset"))
        plot_instability(t, inst, "Composite instability (sample)", thresh=alert, markers=markers)

with tabs[1]:
    st.subheader("Upload a run and diagnose instability")
    uploaded = st.file_uploader("Upload dataset (CSV/TXT/TSV/Excel)", type=["csv","txt","tsv","xlsx","xls"])
    if uploaded is None:
        st.info("Upload a dataset to begin.")
    else:
        df = read_any_table(uploaded)
        st.dataframe(df.head(40), use_container_width=True)
        time_choice = st.selectbox("Select time column (or use index)", ["<use index>"] + list(df.columns))
        time_col = None if time_choice == "<use index>" else time_choice
        df2, tcol = coerce_time_axis(df, time_col)
        numeric_cols = select_numeric_columns(df2, exclude=[tcol, "_t", "timestamp"])
        default = numeric_cols[:min(4, len(numeric_cols))]
        signals = st.multiselect("Signals to analyze", options=numeric_cols, default=default)
        if not signals:
            st.warning("Select at least one numeric signal.")
        else:
            plot_timeseries(df2, tcol, signals, "Signals")
            t, X, fps = make_feature_matrix(df2, tcol, signals, win=win)
            inst = combine_instability(fps)
            onset = earliest_failure_point(inst, t, thresh=alert)
            markers=[]
            if onset is not None:
                markers.append((onset, "Likely onset"))
            plot_instability(t, inst, "Composite Instability Score", thresh=alert, markers=markers)
            summary = {
                "workflow": vertical,
                "n_rows": int(len(df2)),
                "signals": signals,
                "rolling_window": int(win),
                "alert_threshold": float(alert),
                "likely_onset_t": None if onset is None else float(onset),
                "max_instability": float(np.max(inst)),
                "mean_instability": float(np.mean(inst)),
            }
            st.json(summary)
            out = df2.copy()
            out["instability"] = inst
            st.session_state["last_run"] = {"out": out, "summary": summary}

with tabs[2]:
    st.subheader("Compare runs: good baseline vs candidates")
    base_file = st.file_uploader("Upload GOOD baseline run", type=["csv","txt","tsv","xlsx","xls"], key="base")
    cand_files = st.file_uploader("Upload candidate runs", type=["csv","txt","tsv","xlsx","xls"], accept_multiple_files=True, key="cand")
    if base_file is None or not cand_files:
        st.info("Upload a baseline + at least one candidate.")
    else:
        base_df = read_any_table(base_file)
        time_choice = st.selectbox("Time column (baseline & candidates)", ["<use index>"] + list(base_df.columns), key="time_cmp")
        time_col = None if time_choice == "<use index>" else time_choice
        base_df2, tcol = coerce_time_axis(base_df, time_col)
        numeric_cols = select_numeric_columns(base_df2, exclude=[tcol, "_t", "timestamp"])
        default = numeric_cols[:min(4, len(numeric_cols))]
        signals = st.multiselect("Signals to compare (must exist in all)", options=numeric_cols, default=default, key="sig_cmp")
        if not signals:
            st.warning("Select at least one signal.")
        else:
            tb, Xb, fpsb = make_feature_matrix(base_df2, tcol, signals, win=win)
            results=[]
            for f in cand_files:
                df = read_any_table(f)
                df2, tcol2 = coerce_time_axis(df, time_col)
                missing=[s for s in signals if s not in df2.columns]
                if missing:
                    results.append({"run": f.name, "status": f"Missing columns: {missing}"})
                    continue
                t, X, fps = make_feature_matrix(df2, tcol2, signals, win=win)
                inst = combine_instability(fps)
                onset = earliest_failure_point(inst, t, thresh=alert)
                d = distance_to_baseline(X, Xb)
                early = max(50, min(250, len(d)//5))
                risk = float(np.mean(d[:early]) + 0.75*np.mean(inst[:early]) + 0.25*np.max(inst[:early]))
                results.append({
                    "run": f.name,
                    "status": "OK",
                    "relative_risk": risk,
                    "likely_onset_t": None if onset is None else float(onset),
                    "max_instability": float(np.max(inst)),
                    "mean_instability": float(np.mean(inst)),
                    "mean_distance_to_good": float(np.mean(d)),
                })
            res_df = pd.DataFrame(results)
            if "relative_risk" in res_df.columns:
                res_df = res_df.sort_values(["status","relative_risk"], ascending=[True, False])
            st.dataframe(res_df, use_container_width=True)
            st.session_state["compare_table"] = res_df

with tabs[3]:
    st.subheader("Export a zipped report")
    files={}
    last = st.session_state.get("last_run")
    comp = st.session_state.get("compare_table")
    if last:
        files["diagnose_run_with_instability.csv"] = last["out"].to_csv(index=False).encode("utf-8")
        files["diagnose_summary.json"] = pd.Series(last["summary"]).to_json(indent=2).encode("utf-8")
    if comp is not None:
        files["compare_ranking.csv"] = comp.to_csv(index=False).encode("utf-8")
    if not files:
        st.info("Run an analysis first.")
    else:
        zbytes = export_report_zip(files)
        st.download_button("Download report .zip", zbytes, file_name="aliona_report.zip")
    st.divider()
    st.write("Contact:  alionalabs@gmail.com")
