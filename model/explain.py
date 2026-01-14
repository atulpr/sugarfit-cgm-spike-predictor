def generate_explanation(row, coef_df):
    reasons = []

    if row["carbs_last_30m"] > 30:
        reasons.append(
            f"a high recent carb intake of {int(row['carbs_last_30m'])}g in the last 30 minutes"
        )

    if row["glucose_delta_30m"] > 10:
        reasons.append(
            f"a rapid glucose rise of {row['glucose_delta_30m']:.1f} mg/dL over the last 30 minutes"
        )

    if row["time_since_last_meal"] < 30:
        reasons.append(
            f"very recent meal timing ({int(row['time_since_last_meal'])} minutes ago)"
        )

    if not reasons:
        return (
            "Glucose levels are currently stable with no strong recent meal or "
            "trend-based risk factors indicating an imminent spike."
        )

    explanation = (
        "The predicted spike risk is elevated primarily due to "
        + ", combined with ".join(reasons)
        + "."
    )

    return explanation
