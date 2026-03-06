import matplotlib.pyplot as plt


def plot_ranking(saw, topsis):
    fig, ax = plt.subplots()
    ax.scatter(saw, topsis)
    ax.set_xlabel("SAW Score")
    ax.set_ylabel("TOPSIS Score")

    return fig