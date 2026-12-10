"""Анализ датасета HuffPost News Category Dataset v3.

Запуск из корневой папки проекта:
    python analysis.py

Скрипт создаёт таблицы CSV, графики Matplotlib и текстовый отчёт в output/.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "News_Category_Dataset_v3.json"
OUTPUT_DIR = BASE_DIR / "output"

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)
LOGGER = logging.getLogger(__name__)

# Учтены наиболее распространённые сокращения и учёные степени,
# которые встречаются в поле authors и не являются отдельными авторами.
CREDENTIALS = {
    "jr", "jr.", "sr", "sr.", "ii", "iii", "iv", "md", "m.d.",
    "mph", "m.p.h.", "phd", "ph.d.", "ma", "m.a.", "ms", "m.s.",
    "msc", "mba", "fache", "cpc", "clc", "mft", "cch", "ceds",
    "bri", "esq", "esquire", "rn", "lcsw", "licsw", "cgp", "facp",
    "facsm", "faap", "d.o.", "do", "dph", "edd", "pharmd", "m.ed.",
    "m.ed", "mbe", "msw", "m.s.w.", "ba", "b.a.", "bs", "b.s.",
    "jd", "j.d.", "cpa", "mpa", "m.p.a.", "mfa", "m.f.a.", "dds",
    "d.d.s.", "dvm", "d.v.m.", "psy.d.",
}

PUBLISHER_LABELS = {
    "ap", "reuters", "associated press", "the associated press",
    "the huffington post", "huffpost", "factcheck.org", "propublica",
    "propublica/wnyc", "wnyc", "live science", "livescience",
    "livescience.com", "buzzfeed shopping", "yahoo news", "mother jones",
    "center for public integrity", "the conversation", "kitchen daily",
    "editorial partner",
}

SOURCE_SUFFIX_RE = re.compile(
    r"(?:,\s*(?:AP|Reuters|Associated Press|The Associated Press|"
    r"The Huffington Post|HuffPost|FactCheck\.org|ProPublica/WNYC|"
    r"ProPublica|WNYC|Live Science|LiveScience\.com|LiveScience|"
    r"BuzzFeed Shopping|Yahoo News and Mother Jones|"
    r"Center for Public Integrity|The Conversation|Kitchen Daily))+$",
    flags=re.IGNORECASE,
)

ROLE_START_RE = re.compile(
    r",\s*(?:Mayor\b|Chair\b|President\b|CEO\b|Founder\b|Editor\b|"
    r"Author\b|Writer\b|Special To\b|Correspondent\b|Contributing\b|"
    r"Minister\b|Governor\b|Senator\b|Professor\b|Director\b)",
    flags=re.IGNORECASE,
)


# Простая проверка на служебную подпись, степень или издательскую организацию.
def _is_metadata(value: str) -> bool:
    normalized = value.casefold().strip(" ,.")
    if normalized in CREDENTIALS or normalized in PUBLISHER_LABELS:
        return True
    return bool(
        re.match(
            r"^(?:the |special to |mayor of |chair of |president of |"
            r"founder of |editor of |writer of |professor of |ceo of )",
            normalized,
        )
    )


def count_authors(authors: object) -> Optional[int]:
    """Возвращает число авторов, указанных в byline, или None.

    Поле authors в исходном файле не имеет единого строгого формата.
    Поэтому применяются эвристические правила: отделяются соавторы по
    and / & / ; и запятым, удаляются пометки агентств, биографии Contributor
    и распространённые степени. Пустые и неразбираемые подписи исключаются
    из расчёта среднего, а не трактуются как ноль авторов.
    """
    if not isinstance(authors, str) or not authors.strip():
        return None

    text = " ".join(authors.replace("\n", " ").split()).strip()
    text = re.sub(r"^By\s+", "", text, flags=re.IGNORECASE)

    # Отбрасываем описание профиля после пометки Contributor.
    contributor_match = re.search(r",\s*Contributor", text, flags=re.IGNORECASE)
    if contributor_match:
        text = text[: contributor_match.start()].strip(" ,")
    else:
        contributor_match = re.search(r"Contributor", text, flags=re.IGNORECASE)
        if contributor_match and contributor_match.start() > 0:
            text = text[: contributor_match.start()].strip(" ,")

    # В некоторых строках профиль автора отделён вертикальной чертой.
    if "|" in text:
        text = text.split("|", maxsplit=1)[0].strip(" ,")

    text = re.sub(r"^Writing by\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(
        r";\s*(?:Editing|Reporting|Writing)\s+by\s+",
        "|",
        text,
        flags=re.IGNORECASE,
    )

    # Разделяем явно обозначенных соавторов.
    text = re.sub(r"\s*,?\s+and\s+|\s*&\s*", "|", text, flags=re.IGNORECASE)

    author_names: list[str] = []
    for block in text.split("|"):
        block = re.sub(
            r"^(?:Editing|Reporting|Writing)\s+by\s+",
            "",
            block,
            flags=re.IGNORECASE,
        ).strip(" ,")
        block = SOURCE_SUFFIX_RE.sub("", block).strip(" ,")
        block = ROLE_START_RE.split(block, maxsplit=1)[0].strip(" ,")

        # Запятые используются в датасете для перечисления соавторов.
        # Однословные степени/инициалы и служебные подписи отбрасываются.
        for candidate in re.split(r",\s*", block):
            candidate = candidate.strip(" ,.")
            if not candidate or _is_metadata(candidate):
                continue
            if re.match(
                r"^(?:AP|Reuters|Contributor|Special To HuffPost)\b",
                candidate,
                flags=re.IGNORECASE,
            ):
                continue
            if re.search(
                r"\b(?:Mayor|Chair|Founder|President|CEO|Editor|Author|Writer|"
                r"Professor|Director|Correspondent|Advocate|Consultant|Journalist|"
                r"Producer|Photographer|Speaker|Activist|Coach|Strategist|Partner|"
                r"Attorney|Lawyer|Minister|Governor|Senator)\b",
                candidate,
                flags=re.IGNORECASE,
            ):
                continue
            if len(candidate.split()) >= 2:
                author_names.append(candidate)

    # Убираем повтор одного и того же имени внутри одной подписи.
    unique_names = list(dict.fromkeys(name.casefold() for name in author_names))
    if unique_names:
        return len(unique_names)

    # Оставляем одиночный псевдоним/название авторской организации,
    # если это не известная редакция или новостное агентство.
    remainder = text.strip(" ,")
    if remainder and len(remainder.split()) == 1 and not _is_metadata(remainder):
        return 1
    return None


def load_dataset(path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Загружает JSON Lines и выполняет базовую очистку."""
    if not path.exists():
        raise FileNotFoundError(
            f"Не найден датасет: {path}\n"
            "Поместите News_Category_Dataset_v3.json в папку data."
        )

    LOGGER.info("Загрузка датасета: %s", path)
    data = pd.read_json(path, lines=True, encoding="utf-8")
    initial_rows = len(data)
    duplicates = int(data.duplicated().sum())
    data = data.drop_duplicates().copy()

    missing_category = int(data["category"].isna().sum())
    data = data.dropna(subset=["category"]).copy()
    data["category"] = data["category"].astype(str).str.strip()
    data = data[data["category"] != ""].copy()

    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["author_count"] = data["authors"].apply(count_authors)

    cleaning_info = {
        "initial_rows": initial_rows,
        "duplicates_removed": duplicates,
        "rows_after_cleaning": len(data),
        "missing_categories_removed": missing_category,
        "empty_author_fields": int(
            data["authors"].fillna("").astype(str).str.strip().eq("").sum()
        ),
        "unparsed_author_byline": int(
            (data["authors"].fillna("").astype(str).str.strip().ne("")
             & data["author_count"].isna()).sum()
        ),
        "articles_with_author_count": int(data["author_count"].notna().sum()),
        "category_count": int(data["category"].nunique()),
    }
    return data, cleaning_info


def build_category_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Считает число статей и среднее число указанных авторов по категориям."""
    summary = (
        data.groupby("category", as_index=False)
        .agg(
            article_count=("category", "size"),
            articles_with_author_info=("author_count", "count"),
            total_listed_authors=("author_count", "sum"),
            average_authors_per_article=("author_count", "mean"),
            median_authors_per_article=("author_count", "median"),
        )
    )
    summary["author_coverage_pct"] = (
        summary["articles_with_author_info"] / summary["article_count"] * 100
    )
    summary = summary.sort_values("article_count", ascending=False).reset_index(drop=True)
    return summary


def save_category_chart(summary: pd.DataFrame, output_dir: Path) -> None:
    """Горизонтальная диаграмма распределения статей по всем категориям."""
    plotted = summary.sort_values("article_count", ascending=True)
    height = max(12, len(plotted) * 0.34)
    fig, ax = plt.subplots(figsize=(13, height))
    ax.barh(plotted["category"], plotted["article_count"])
    ax.set_title("Количество новостных статей по категориям")
    ax.set_xlabel("Количество статей")
    ax.set_ylabel("Категория")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output_dir / "01_articles_by_category.png", dpi=180, bbox_inches="tight")


def save_correlation_chart(summary: pd.DataFrame, rho: float, output_dir: Path) -> None:
    """Диаграмма рассеивания для проверки исследовательской гипотезы."""
    x = summary["article_count"].to_numpy(dtype=float)
    y = summary["average_authors_per_article"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.scatter(x, y, alpha=0.8)
    ax.set_xscale("log")
    ax.set_title("Количество статей и среднее число авторов по категориям")
    ax.set_xlabel("Количество статей в категории")
    ax.set_ylabel("Среднее число авторов на статью")
    ax.text(
        0.02,
        0.97,
        f"Коэффициент Спирмена: {rho:.3f}",
        transform=ax.transAxes,
        va="top",
        bbox={"boxstyle": "round", "alpha": 0.12},
    )
    # Подписываем несколько заметных точек, а не все 42 категории,
    # чтобы надписи не перекрывали друг друга.
    label_categories = {"POLITICS", "THE WORLDPOST", "WORLD NEWS", "U.S. NEWS"}
    for _, row in summary.iterrows():
        if row["category"] in label_categories:
            ax.annotate(
                row["category"],
                (row["article_count"], row["average_authors_per_article"]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
            )

    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "02_articles_vs_average_authors.png", dpi=180)


def calculate_correlation(summary: pd.DataFrame) -> tuple[float, float]:
    """Считает rho Спирмена Pandas и одностороннее p-value SciPy.

    Направленная альтернатива соответствует H1: положительная связь.
    """
    matrix = summary[
        ["article_count", "average_authors_per_article"]
    ].corr(method="spearman")
    rho = float(matrix.iloc[0, 1])
    scipy_result = spearmanr(
        summary["article_count"],
        summary["average_authors_per_article"],
        alternative="greater",
    )
    return rho, float(scipy_result.pvalue)


def write_report(
    data: pd.DataFrame,
    summary: pd.DataFrame,
    cleaning_info: dict[str, int],
    rho: float,
    p_value: float,
    output_dir: Path,
) -> None:
    """Сохраняет основные результаты в читаемый текстовый файл."""
    known_authors = data["author_count"].dropna().to_numpy(dtype=float)
    overall_mean = float(np.mean(known_authors)) if known_authors.size else float("nan")
    overall_median = float(np.median(known_authors)) if known_authors.size else float("nan")
    top = summary.head(5)

    alpha = 0.05
    if rho > 0 and p_value < alpha:
        conclusion = (
            "Есть статистические основания поддержать H1: выявлена положительная "
            "монотонная связь на уровне значимости 0,05."
        )
    else:
        conclusion = (
            "H1 не получила статистической поддержки: положительная связь не "
            "подтверждена на уровне значимости 0,05. Это не доказывает полного "
            "отсутствия связи."
        )

    lines = [
        "АНАЛИЗ NEWS_CATEGORY_DATASET_V3",
        "=" * 36,
        "",
        "1. ОПИСАНИЕ И ОЧИСТКА ДАННЫХ",
        f"Строк в исходном файле: {cleaning_info['initial_rows']}",
        f"Удалено полных дубликатов: {cleaning_info['duplicates_removed']}",
        f"Строк после очистки: {cleaning_info['rows_after_cleaning']}",
        f"Категорий: {cleaning_info['category_count']}",
        f"Пустых полей authors: {cleaning_info['empty_author_fields']}",
        f"Неразобранных непустых авторских подписей: {cleaning_info['unparsed_author_byline']}",
        f"Статей с распознанной авторской подписью: {cleaning_info['articles_with_author_count']}",
        "",
        "2. ОБЩИЕ ПОКАЗАТЕЛИ",
        f"Среднее количество указанных авторов на статью с заполненной подписью: {overall_mean:.3f}",
        f"Медианное количество указанных авторов: {overall_median:.0f}",
        "",
        "3. ПЯТЬ КАТЕГОРИЙ С НАИБОЛЬШИМ ЧИСЛОМ СТАТЕЙ",
    ]
    for _, row in top.iterrows():
        lines.append(
            f"{row['category']}: {int(row['article_count'])} статей; "
            f"среднее число авторов = {row['average_authors_per_article']:.3f}; "
            f"заполненность authors = {row['author_coverage_pct']:.1f}%"
        )
    lines.extend([
        "",
        "4. ПРОВЕРКА ГИПОТЕЗЫ",
        "H1: чем больше статей в категории, тем больше среднее число авторов на статью.",
        "H0: положительная монотонная связь между этими показателями отсутствует.",
        f"Коэффициент ранговой корреляции Спирмена (Pandas): {rho:.4f}",
        f"Одностороннее p-value для H1 (SciPy): {p_value:.4f}",
        f"Уровень значимости alpha: {alpha:.2f}",
        conclusion,
        "",
        "5. МЕТОДИЧЕСКИЕ ОГРАНИЧЕНИЯ",
        "Среднее число авторов рассчитывается только для статей, где авторская подпись "
        "указана и распознана. Пустые подписи не считаются нулём авторов.",
        "Поле authors в исходном датасете является текстовым и неоднородным. "
        "Количество авторов определяется эвристическим разбором списка имён: "
        "учитываются and, &, запятые и роли редакторов; отбрасываются подписи агентств, "
        "служебные слова, степени и описания Contributor. Поэтому результат следует "
        "трактовать как оценку числа авторов, явно перечисленных в byline.",
        "Корреляция между агрегированными показателями по 42 категориям не означает "
        "причинно-следственную связь. Она описывает только этот датасет.",
    ])
    (output_dir / "analysis_report.txt").write_text("\n".join(lines), encoding="utf-8")


def run_analysis(
    data_path: Path = DATA_PATH,
    output_dir: Path = OUTPUT_DIR,
    show_plots: bool = False,
) -> dict[str, float | int]:
    """Выполняет анализ, сохраняет две основные диаграммы и показывает их."""
    output_dir.mkdir(parents=True, exist_ok=True)
    data, cleaning_info = load_dataset(data_path)
    summary = build_category_summary(data)

    rho, p_value = calculate_correlation(summary)

    summary.to_csv(output_dir / "category_statistics.csv", index=False, encoding="utf-8-sig")
    data[["category", "headline", "authors", "date", "author_count"]].to_csv(
        output_dir / "prepared_news_data.csv", index=False, encoding="utf-8-sig"
    )

    save_category_chart(summary, output_dir)
    save_correlation_chart(summary, rho, output_dir)

    # Сначала сохраняем все графики, затем показываем их одним окном/набором окон.
    if show_plots:
        LOGGER.info("Открываю графики Matplotlib. Закройте окна графиков, чтобы завершить программу.")
        plt.show()
    plt.close("all")

    write_report(data, summary, cleaning_info, rho, p_value, output_dir)

    results: dict[str, float | int] = {
        **cleaning_info,
        "spearman_rho": rho,
        "spearman_one_sided_p_value": p_value,
        "overall_average_authors": float(data["author_count"].mean()),
    }
    (output_dir / "analysis_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    LOGGER.info("Анализ завершён. Результаты сохранены в: %s", output_dir)
    LOGGER.info("Всего статей: %s; категорий: %s", len(data), data["category"].nunique())
    LOGGER.info("Spearman rho (Pandas): %.4f", rho)
    LOGGER.info("Одностороннее p-value (SciPy): %.4f", p_value)
    LOGGER.info("Вывод: %s", "гипотеза поддержана" if rho > 0 and p_value < 0.05 else "гипотеза не подтверждена")
    return results


if __name__ == "__main__":
    try:
        run_analysis(show_plots=True)
    except (FileNotFoundError, ValueError, KeyError) as error:
        LOGGER.error("Не удалось выполнить анализ: %s", error)
        raise SystemExit(1) from error
