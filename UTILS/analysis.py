def summarize_coaches(coaches, classify):
    summary = []
    for coach in coaches:
        history = coach["history"]
        if not history:
            continue

        average = round(sum(history) / len(history), 1)
        latest = history[-1]
        level = classify(latest)
        summary.append({
            "Coach": coach["label"],
            "Processed frames": len(history),
            "Latest passengers": latest,
            "Average passengers": average,
            "Peak passengers": max(history),
            "Latest status": level,
        })

    return summary


def recommend_coach(summary):
    if not summary:
        return None
    return sorted(
        summary,
        key=lambda row: (
            row["Latest passengers"],
            row["Average passengers"],
            row["Peak passengers"],
        ),
    )[0]
