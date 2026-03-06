import matplotlib.pyplot as plt


def decision_map(saw_scores, topsis_scores, labels):
    fig, ax = plt.subplots()
    ax.scatter(saw_scores, topsis_scores)
    for i, label in enumerate(labels):
        ax.annotate(label,
                    (saw_scores[i], topsis_scores[i]),
                    fontsize=8)
    ax.set_xlabel("SAW Score")
    ax.set_ylabel("TOPSIS Score")
    ax.set_title("MADM Decision Map")
    return fig