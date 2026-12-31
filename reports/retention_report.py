import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium")


@app.cell
def _():
    import sys
    from pathlib import Path

    import marimo as mo
    import plotly.express as px
    import plotly.graph_objects as go
    import polars as pl

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))

    from ab_testing import analyze_gamerounds, analyze_retention, srm_pvalue, srm_worst_case
    from cohorts import (
        fit_cox,
        kaplan_meier,
        logrank_pvalue,
        retention_matrix,
        segment_users,
        silhouette_by_k,
        survival_table,
    )
    from event_generator import generate_events, load_cookie_cats

    return (
        analyze_gamerounds,
        analyze_retention,
        fit_cox,
        generate_events,
        go,
        kaplan_meier,
        load_cookie_cats,
        logrank_pvalue,
        mo,
        pl,
        px,
        retention_matrix,
        root,
        segment_users,
        silhouette_by_k,
        srm_pvalue,
        srm_worst_case,
        survival_table,
    )


@app.cell
def _(generate_events, load_cookie_cats, root, survival_table):
    users = load_cookie_cats(root / "data" / "cookie_cats.csv")
    events = generate_events(users, seed=42)
    surv = survival_table(events)
    return events, surv, users


@app.cell
def _(analyze_retention, mo, pl, srm_pvalue, srm_worst_case, users):
    ab = analyze_retention(users)
    d7 = ab.filter(pl.col("metric") == "retention_7").row(0, named=True)
    sizes = dict(users.group_by("version").len().iter_rows())
    srm_p = srm_pvalue(sizes["gate_30"], sizes["gate_40"])
    worst = srm_worst_case(users)
    loss_j1 = 1 - users["retention_1"].mean()
    ret_j7 = users["retention_7"].mean()

    mo.vstack(
        [
            mo.md("# Rétention Cookie Cats : rapport pour le Product Manager"),
            mo.hstack(
                [
                    mo.stat(f"{users.height:,}", label="Utilisateurs"),
                    mo.stat(f"{loss_j1:.1%}", label="Absents à J+1"),
                    mo.stat(f"{ret_j7:.1%}", label="Présents à J+7"),
                    mo.stat(f"{100 * d7['diff']:.2f} pt", label="gate_40 - gate_30 à J+7"),
                ],
                widths="equal",
            ),
        ]
    )
    return ab, d7, loss_j1, ret_j7, srm_p, worst


@app.cell
def _(ab, analyze_gamerounds, mo, pl, srm_p, users, worst):
    _rounds = analyze_gamerounds(users)
    _table = ab.select(
        "metric",
        gate_30_pct=(100 * pl.col("rate_control")).round(2),
        gate_40_pct=(100 * pl.col("rate_treatment")).round(2),
        ecart_pt=(100 * pl.col("diff")).round(2),
        ic_bas=(100 * pl.col("boot_low")).round(2),
        ic_haut=(100 * pl.col("boot_high")).round(2),
        p_holm=pl.col("p_holm").round(4),
        h_cohen=pl.col("cohen_h").round(3),
    )
    mo.vstack(
        [
            mo.md("## 1. Test A/B (données observées)"),
            mo.ui.table(_table, selection=None),
            mo.md(
                f"**Déséquilibre d'assignation** : p = {srm_p:.4f}. Scénario défavorable : "
                f"écart J+7 de {100 * worst['diff']:.2f} pt, p = {worst['p_value']:.3f}."
            ),
            mo.md("**Parties jouées** selon le traitement des outliers"),
            mo.ui.table(_rounds["means"], selection=None),
            mo.md(
                f"Mann-Whitney p = {_rounds['mannwhitney_p']:.4f}, "
                f"delta de Cliff = {_rounds['cliffs_delta']:.4f}."
            ),
        ]
    )
    return


@app.cell
def _(mo):
    cohort_by = mo.ui.dropdown(["semaine", "canal", "version"], value="semaine", label="Cohortes")
    survival_by = mo.ui.dropdown(["version", "channel"], value="version", label="Survie par")
    mo.vstack(
        [
            mo.md("## 2. Cohortes et survie"),
            mo.callout("Données simulées hors J+1 et J+7 : démonstration de méthode.", kind="warn"),
            cohort_by,
        ]
    )
    return cohort_by, survival_by


@app.cell
def _(cohort_by, events, px, retention_matrix):
    _m = retention_matrix(events, cohort_by.value)
    _days = [c for c in _m.columns if c not in ("cohort", "size", "0")]
    px.imshow(
        100 * _m.select(_days).to_numpy(),
        x=[f"J+{d}" for d in _days],
        y=[str(c) for c in _m["cohort"]],
        aspect="auto",
        color_continuous_scale="Blues",
        labels={"color": "Rétention %"},
    )
    return


@app.cell
def _(survival_by):
    survival_by
    return


@app.cell
def _(go, kaplan_meier, logrank_pvalue, surv, survival_by):
    _fig = go.Figure()
    for _name, _km in kaplan_meier(surv, survival_by.value).items():
        _s = _km.survival_function_
        _fig.add_scatter(x=_s.index, y=_s[_name], name=_name, line_shape="hv")
    _fig.update_layout(
        title=f"Kaplan-Meier, log-rank p = {logrank_pvalue(surv, survival_by.value):.4f}",
        xaxis_title="Jours",
        yaxis_title="Part non churnée",
    )
    _fig
    return


@app.cell
def _(fit_cox, mo, pl, surv):
    _summary = fit_cox(surv).summary[
        ["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]
    ]
    mo.vstack(
        [
            mo.md("**Modèle de Cox** (rapport supérieur à 1 : churn plus rapide)"),
            mo.ui.table(pl.from_pandas(_summary.round(4).reset_index()), selection=None),
        ]
    )
    return


@app.cell
def _(mo):
    k = mo.ui.slider(3, 4, value=4, label="Nombre de personas", show_value=True)
    mo.vstack([mo.md("## 3. Personas (variables observées)"), k])
    return (k,)


@app.cell
def _(k, mo, pl, px, segment_users, silhouette_by_k, users):
    personas = segment_users(users, k.value)
    _shown = personas.with_columns(
        (pl.col("part", "ret_j1", "ret_j7") * 100).round(1),
    )
    mo.vstack(
        [
            mo.ui.table(_shown, selection=None),
            px.bar(_shown, x="persona", y="part", labels={"part": "Part des joueurs (%)"}),
            mo.md("Silhouette selon le nombre de groupes"),
            mo.ui.table(silhouette_by_k(users), selection=None),
        ]
    )
    return (personas,)


@app.cell
def _(d7, loss_j1, mo, ret_j7, srm_p, users):
    _lost_after_j1 = users.filter(users["retention_1"] & ~users["retention_7"]).height
    _gate = (
        "Garder la porte au niveau 30"
        if d7["ci_high"] < 0
        else "Ne pas déplacer la porte : aucun gain démontré"
    )
    _audit = "Auditer l'assignation avant le prochain test." if srm_p < 0.01 else ""
    mo.md(
        f"""
    ## 4. Recommandations priorisées

    | Priorité | Action | Constat | Mesure de succès |
    |---|---|---|---|
    | 1 | {_gate}. {_audit} | Écart J+7 : {100 * d7["diff"]:.2f} pt | Aucun développement requis |
    | 2 | Tester un onboarding raccourci en A/B | {loss_j1:.1%} absents à J+1 | Rétention J+1 |
    | 3 | Tester une relance entre J+2 et J+6 | {_lost_after_j1:,} joueurs présents à J+1, absents à J+7 | Rétention J+7 (actuelle : {ret_j7:.1%}) |
    | 4 | Journaliser sessions, niveaux, canal et achats réels | Cohortes aujourd'hui simulées | Matrices sur données réelles |

    Les actions 2 et 3 sont des hypothèses à tester : les données montrent **quand** les
    joueurs manquent, pas **pourquoi**.
    """
    )
    return


if __name__ == "__main__":
    app.run()
