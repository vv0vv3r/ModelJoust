import altair as alt
import pandas as pd
import streamlit as st

from charts import ACCENT_COLOR, CATEGORY_AXIS, LABEL_STYLE, bar_y_domain, model_color_scale
from db import supabase
from formatting import polish_plural
from metrics import add_last_known_price, direction_hit_rate
from theme import apply_theme

apply_theme()

st.title("Porównanie modeli")

# Wszystkie metryki na tej stronie liczone w tym samym oknie, w którym system
# wybiera model aktywny (rolling_mape_window_days z konfiguracji, zmienialne
# w panelu admina) - MAPE wychodzi wtedy identyczne z kroczącym MAPE z
# system_logs, a MAE/RMSE/trafność dotyczą tego samego okresu.
window_resp = (
    supabase.table("pipeline_config")
    .select("value")
    .eq("key", "rolling_mape_window_days")
    .eq("active", True)
    .execute()
)
# Zapas na wypadek braku wiersza - wartość domyślna z config.py.
window_days = int(window_resp.data[0]["value"]) if window_resp.data else 14

# --- Dane ---
models_resp = supabase.table("models_logs").select(
    "id, model_type, model_version, is_active, selected_features, created_at"
).execute()
models_df = pd.DataFrame(models_resp.data or [])
if models_df.empty:
    st.info("Brak jeszcze żadnych danych.")
    st.stop()

model_order = models_df.groupby("model_type")["created_at"].min().sort_values().index.tolist()

log_resp = supabase.table("system_logs").select("log_date, active_model, mape").order("log_date").execute()
system_df = pd.DataFrame(log_resp.data or [])
if system_df.empty:
    st.info("Brak jeszcze danych w system_logs.")
    st.stop()
active_model = system_df.iloc[-1]["active_model"]

# Okno jak w prediction_evaluation.py: od (ostatni dzień - window_days) do
# ostatniego dnia włącznie, czyli window_days + 1 dni kalendarzowych.
window_end = pd.Timestamp(system_df.iloc[-1]["log_date"])
window_start = window_end - pd.Timedelta(days=window_days)
st.caption(
    f"Metryki z okna, w którym system wybiera model aktywny: "
    f"{window_start:%d.%m.%Y}–{window_end:%d.%m.%Y} "
    f"(bieżący dzień i {window_days} poprzednich dni kalendarzowych)"
)

# --- Zestawienie modeli ---
st.subheader("Zestawienie modeli")

versions_df = models_df.groupby("model_type").size().reindex(model_order)
active_rows = models_df[models_df["is_active"]].set_index("model_type")

cols = st.columns(len(model_order))
for col, model_type in zip(cols, model_order):
    active_row = active_rows.loc[model_type] if model_type in active_rows.index else None
    n_features = len(active_row["selected_features"]) if active_row is not None and active_row["selected_features"] else 0
    n_versions_text = polish_plural(int(versions_df[model_type]), "wersja", "wersje", "wersji")
    n_features_text = polish_plural(n_features, "cecha", "cechy", "cech")

    is_active = model_type == active_model
    border_color = "#22C55E" if is_active else "#2A2F3A"
    background = "rgba(34, 197, 94, 0.08)" if is_active else "transparent"
    col.markdown(
        f"""
        <div style='border:2px solid {border_color}; border-radius:8px; padding:0.9rem 1rem;
                    background:{background};'>
            <div style='font-weight:600;'>{model_type}</div>
            <div style='color:#94a3b8; font-size:0.85rem; margin-top:0.2rem;'>{n_versions_text} · {n_features_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")
st.divider()

# --- Metryki ---
st.subheader("Metryki")
st.caption(f"(okno wyboru modelu aktywnego: {window_days + 1} dni kalendarzowych)")

id_to_type = dict(zip(models_df["id"], models_df["model_type"]))
recent_resp = (
    supabase.table("model_predictions")
    .select("target_date, model_id, predicted_value, actual_value, error_value")
    .eq("status", "evaluated")
    .gte("target_date", f"{window_start:%Y-%m-%d}")
    .lte("target_date", f"{window_end:%Y-%m-%d}")
    .execute()
)
recent_df = pd.DataFrame(recent_resp.data or [])

if not recent_df.empty:
    recent_df["target_date"] = pd.to_datetime(recent_df["target_date"])
    recent_df["model_type"] = recent_df["model_id"].map(id_to_type)
    # Ostatnia znana cena = prognoza modelu naiwnego na ten sam dzień, więc
    # pierwszy dzień okna też ma punkt odniesienia (metrics.py).
    recent_df = add_last_known_price(recent_df)

    metric_rows = []
    for model_type in model_order:
        sub = recent_df[recent_df["model_type"] == model_type]
        if sub.empty:
            continue
        # MAPE liczone tak jak w prediction_evaluation.py (krok 2) - w tym
        # samym oknie daje tę samą wartość co kroczące MAPE w system_logs.
        mape = ((sub["predicted_value"] - sub["actual_value"]).abs() / sub["actual_value"].abs()).mean() * 100
        mae = sub["error_value"].abs().mean()
        rmse = (sub["error_value"] ** 2).mean() ** 0.5
        hit_rate = direction_hit_rate(sub)

        metric_rows.append({
            "model": model_type,
            "MAPE": mape,
            "MAE": mae,
            "RMSE": rmse,
            "Trafność": hit_rate,
        })

    metrics_df = pd.DataFrame(metric_rows)

    def metric_chart(value_col: str, title: str, fmt: str, higher_is_better: bool = False) -> alt.LayerChart | None:
        sub_df = metrics_df.dropna(subset=[value_col]).copy()
        if sub_df.empty:  # np. trafność kierunku, gdy w oknie jest tylko model naiwny
            return None
        winner = sub_df["model"][sub_df[value_col].idxmax() if higher_is_better else sub_df[value_col].idxmin()]
        # Reszta słupków przygaszona (opacity), zwycięzca w pełnej sile +
        # złota obwódka
        sub_df["is_winner"] = sub_df["model"] == winner

        # Oś x zawsze ze wszystkimi modelami z tabeli - model bez wartości
        # (model naiwny w trafności kierunku: nie wskazuje kierunku) dostaje
        # zamiast słupka napis "nie dotyczy", a nie zero, które wyglądałoby
        # jak najgorszy wynik.
        x_domain = [m for m in model_order if m in set(metrics_df["model"])]
        na_df = metrics_df[metrics_df[value_col].isna()][["model"]]

        bars = (
            alt.Chart(sub_df)
            .mark_bar()
            .encode(
                x=alt.X("model:N", title=None, sort=x_domain, scale=alt.Scale(domain=x_domain), axis=CATEGORY_AXIS),
                y=alt.Y(f"{value_col}:Q", title=title, scale=alt.Scale(domain=bar_y_domain(sub_df[value_col]))),
                color=alt.Color("model:N", scale=model_color_scale(model_order), legend=None),
                opacity=alt.condition("datum.is_winner", alt.value(1.0), alt.value(0.4)),
                stroke=alt.condition("datum.is_winner", alt.value(ACCENT_COLOR), alt.value(None)),
                strokeWidth=alt.condition("datum.is_winner", alt.value(2.5), alt.value(0)),
                tooltip=[
                    alt.Tooltip("model:N", title="Model"),
                    alt.Tooltip(f"{value_col}:Q", title=title, format=fmt),
                ],
            )
        )
        labels = (
            alt.Chart(sub_df)
            .mark_text(**LABEL_STYLE)
            .encode(
                x=alt.X("model:N", sort=model_order),
                y=f"{value_col}:Q",
                text=alt.Text(f"{value_col}:Q", format=fmt),
                opacity=alt.condition("datum.is_winner", alt.value(1.0), alt.value(0.55)),
                tooltip=alt.value(None),
            )
        )
        layers = [bars, labels]
        if not na_df.empty:
            layers.append(
                alt.Chart(na_df)
                .mark_text(dy=-12, fontSize=12, fontStyle="italic", color="#64748b")
                .encode(
                    x=alt.X("model:N", sort=x_domain),
                    y=alt.datum(0),
                    text=alt.value("nie dotyczy"),
                    tooltip=alt.value(None),
                )
            )
        return alt.layer(*layers).properties(height=240)

    def _show_chart(chart: alt.LayerChart | None) -> None:
        if chart is None:
            st.caption("Brak danych do tej miary w oknie.")
        else:
            st.altair_chart(chart, width="stretch")

    st.caption("Najlepszy wynik w danej kategorii jest wyróżniony")
    row1 = st.columns(2)
    with row1[0]:
        _show_chart(metric_chart("MAPE", "MAPE (%)", ".2f"))
    with row1[1]:
        _show_chart(metric_chart("MAE", "MAE ($)", ".2f"))

    row2 = st.columns(2)
    with row2[0]:
        _show_chart(metric_chart("RMSE", "RMSE ($)", ".2f"))
    with row2[1]:
        _show_chart(metric_chart("Trafność", "Trafność kierunku (%)", ".1f", higher_is_better=True))
else:
    st.info("Brak ocenionych predykcji w oknie wyboru modelu aktywnego.")
