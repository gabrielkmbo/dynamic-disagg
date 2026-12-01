"""Save a figure twice: as drawn, and as the plot alone for slides.

The plot-alone copy (`<name>-plot.png`) drops the figure's title and subtitle, any panel
headings passed in `headings`, and any notes passed in `notes`. Axis labels, tick labels,
legends, workload panel titles and the labels of marks stay, so the plot still reads by itself.
"""

import matplotlib.pyplot as plt


def save(fig, path, headings=(), notes=()):
    fig.savefig(path)
    for text in list(fig.texts):
        if text is not getattr(fig, "_supxlabel", None):     # the shared x label is part of the plot
            text.remove()
    for ax in headings:
        for loc in ("left", "center", "right"):
            ax.set_title("", loc=loc)
    for note in notes:
        note.remove()
    fig.savefig(path.with_name(f"{path.stem}-plot.png"))
    plt.close(fig)
