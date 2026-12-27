import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError(
        "Brak skonfigurowanego GROQ_API_KEY w pliku .env!"
    )

client = Groq(api_key=GROQ_API_KEY)

MODEL_NAME = "openai/gpt-oss-20b"

NAIVE_STATIC_COMMENT = "Model bazowy: prognoza równa ostatniej znanej cenie złota."
NO_PREDICTORS_STATIC_COMMENT = (
    "Model nie znalazł cech, które przewidywałyby jutrzejszą zmianę ceny lepiej niż "
    "średnia historyczna - prognoza to ostatnia cena powiększona o średni dzienny zwrot."
)


def build_llm_comment(
    model_type: str, shap_values: dict | None, predicted_value: float, last_price: float
) -> str:
    """
    Zwraca komentarz w języku naturalnym opisujący dzisiejszą predykcję.
    Dla modelu naiwnego (shap_values=None) - stały tekst, bez wywołania LLM
    (nie ma cech do wytłumaczenia).

    Zmianę ceny, sumę wkładów SHAP i wartość bazową liczy kod, a nie LLM:
    suma wkładów SHAP to prognoza minus wartość bazowa modelu (przeciętna
    prognoza z okresu treningowego), a nie zmiana względem ostatniej ceny.
    Bez tych liczb LLM sam sumował wkłady (z błędami) i mógł napisać, że
    przeważają czynniki dodatnie, choć prognozowany był spadek.
    """
    if model_type == "naive":
        return NAIVE_STATIC_COMMENT
    if not shap_values:
        # Model bez predyktorów (np. Lasso, które wyzerowało wszystkie
        # współczynniki) - nie ma czego tłumaczyć, LLM niepotrzebny.
        return NO_PREDICTORS_STATIC_COMMENT

    sorted_contributions = sorted(shap_values.items(), key=lambda kv: abs(kv[1]), reverse=True)
    contributions_text = "\n".join(
        f"- {feature}: {value:+.2f} USD" for feature, value in sorted_contributions
    )

    change = predicted_value - last_price
    shap_total = sum(shap_values.values())
    base_value = change - shap_total
    if change > 0:
        change_text = f"czyli o {abs(change):.2f} USD więcej"
    elif change < 0:
        change_text = f"czyli o {abs(change):.2f} USD mniej"
    else:
        change_text = "czyli tyle samo"

    prompt = (
        f"Jesteś asystentem opisującym w prosty, zrozumiały sposób predykcję modelu "
        f"typu '{model_type}', przewidującego jutrzejszą cenę złota (w USD). Ostatnia "
        f"znana cena złota to {last_price:.2f} USD, a model przewidział cenę "
        f"{predicted_value:.2f} USD, {change_text}. Na tę zmianę składają się łączny "
        f"wkład wszystkich cech, równy {shap_total:+.2f} USD, oraz stała część modelu, "
        f"równa {base_value:+.2f} USD (przeciętna zmiana prognozowana przez model w "
        f"okresie treningowym, niezależna od dzisiejszych danych). Poniżej wkład (SHAP) "
        f"poszczególnych cech, PRZELICZONY JUŻ NA DOLARY (dodatnia wartość = pchała cenę "
        f"w górę o tyle USD, ujemna = w dół o tyle USD; cechy to dzienne stopy zwrotu "
        f"instrumentów finansowych, 'actual_y' to ostatnia znana stopa zwrotu samego "
        f"złota):\n\n"
        f"{contributions_text}\n\n"
        f"Napisz 2-3 zdania po polsku, prostym językiem (bez żargonu technicznego), "
        f"wyjaśniające, co najbardziej wpłynęło na tę predykcję i w którą stronę. "
        f"Podawaj wkład cech w dolarach, tak jak podano wyżej, nie jako procenty ani "
        f"surowe ułamki. Kierunek wpływu opisuj słowami (podniosła, obniżyła), a kwoty "
        f"podawaj bez znaku minus. Nie sumuj wkładów samodzielnie - pisząc o łącznym "
        f"efekcie, korzystaj wyłącznie z podanych wyżej kwot."
    )

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            # gpt-oss to model rozumujący - rozumowanie wlicza się do max_tokens;
            # przy długiej liście cech potrafiło zużyć cały limit (pusta odpowiedź).
            reasoning_effort="low",
            max_tokens=2000,
        )
        content = (response.choices[0].message.content or "").strip()
        if not content:
            raise ValueError("Groq zwrócił pustą odpowiedź (brak wyjątku)")
        return content
    except Exception as e:
        print(f"Błąd wywołania Groq API: {e}")
        return "Nie udało się wygenerować opisu predykcji (błąd API)."
