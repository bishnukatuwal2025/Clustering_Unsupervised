import matplotlib.pyplot as plt


def create_line_plot(df, x_col: str, y_col: str, title: str, x_label: str, y_label: str):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df[x_col], df[y_col], marker="o")
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True)
    return fig