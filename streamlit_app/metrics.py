"""Miary trafności liczone w aplikacji - wspólne dla stron 'Porównanie modeli'
i 'Historia i jakość'.

Trafność kierunku liczona tak samo jak w simulation/summarize.py: punktem
odniesienia jest ostatnia znana cena w chwili prognozy, czyli prognoza modelu
naiwnego na ten sam target_date. Dni, w których prognoza równa się tej cenie
(model naiwny zawsze - "brak zdania" o kierunku), i dni bez zmiany ceny są
pomijane, więc model naiwny nie dostaje trafności kierunku wcale.
"""
import pandas as pd

NAIVE_MODEL = "naive"


def add_last_known_price(df: pd.DataFrame) -> pd.DataFrame:
    """Dodaje kolumnę 'last_price' (ostatnia znana cena w chwili prognozy).

    Wymaga kolumn target_date, model_type, predicted_value, actual_value.
    Źródło: prognoza modelu naiwnego na ten sam dzień. Gdy jej brak (np.
    pojedynczy dzień bez prognozy naiwnej), awaryjnie rzeczywista cena z
    poprzedniego dnia sesyjnego w danych - dla pierwszego dnia zakresu
    pozostaje wtedy pusta i dzień jest pomijany.
    """
    naive = df[df["model_type"] == NAIVE_MODEL].drop_duplicates("target_date")
    naive_map = dict(zip(naive["target_date"], naive["predicted_value"]))

    actual_series = (
        df.drop_duplicates("target_date").sort_values("target_date")[["target_date", "actual_value"]]
    )
    prev_actual_map = dict(zip(actual_series["target_date"], actual_series["actual_value"].shift(1)))

    df = df.copy()
    df["last_price"] = df["target_date"].map(naive_map)
    df["last_price"] = df["last_price"].fillna(df["target_date"].map(prev_actual_map))
    return df


def direction_hit_rate(sub: pd.DataFrame) -> float:
    """Trafność kierunku (%) dla wierszy jednego modelu z kolumną 'last_price';
    NaN, gdy model ani razu nie wskazał kierunku (np. model naiwny) - NaN, nie
    None, żeby tabele (Styler, na_rep="—") pokazały kreskę, a nie "None"."""
    counted = (
        sub["last_price"].notna()
        & (sub["predicted_value"] != sub["last_price"])
        & (sub["actual_value"] != sub["last_price"])
    )
    if not counted.any():
        return float("nan")
    c = sub[counted]
    hit = ((c["predicted_value"] - c["last_price"]) > 0) == ((c["actual_value"] - c["last_price"]) > 0)
    return float(hit.mean() * 100)
